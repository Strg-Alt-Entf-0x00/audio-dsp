[CmdletBinding()]
param(
    [ValidateSet('Release', 'Debug', 'ASAN', 'TSAN')]
    [string]$Configuration = 'Release',
    [string]$Generator,
    [switch]$PackageTest
)

$ErrorActionPreference = 'Stop'

if ($PackageTest -and $Configuration -ne 'Release') {
    throw 'Package validation requires the Release configuration.'
}

$projectRoot = $PSScriptRoot
$buildFolderName = $Configuration
$buildDirectory = Join-Path $projectRoot (Join-Path '.builds' $buildFolderName)
$logDirectory = Join-Path $projectRoot '.logs'
$timestamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$logName = '{0}_build.log' -f $timestamp
$script:LogPath = Join-Path $logDirectory $logName
$collisionNumber = 1
while (Test-Path -LiteralPath $script:LogPath) {
    $logName = '{0}_build_{1:D2}.log' -f $timestamp, $collisionNumber
    $script:LogPath = Join-Path $logDirectory $logName
    $collisionNumber++
}
$script:Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

New-Item -ItemType Directory -Path $buildDirectory -Force | Out-Null
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
[System.IO.File]::WriteAllText($script:LogPath, '', $script:Utf8NoBom)

function Write-BuildLog {
    param(
        [string]$Message,
        [string]$Level = 'INFO ',
        [string]$Stage = $script:BuildStage
    )
    $now = [DateTimeOffset]::Now
    $line = '[' + $now.ToString('yyyy-MM-dd') + '] [' +
        $now.ToString('HH:mm:ss.fffzzz') + "] [$Level] [$Stage] $Message"
    Write-Host $Message
    [System.IO.File]::AppendAllText($script:LogPath, $line + [Environment]::NewLine, $script:Utf8NoBom)
}

function Get-NormalizedCMakePath {
    param([string]$Path)

    return [System.IO.Path]::GetFullPath($Path).TrimEnd([char[]]@('\', '/'))
}

function Repair-StaleCMakeBuildDirectory {
    param(
        [string[]]$Arguments,
        [string]$Stage
    )

    $buildDirectoryArgument = $null
    $sourceDirectoryArgument = $PSScriptRoot
    for ($index = 0; $index -lt ($Arguments.Count - 1); $index++) {
        if ($Arguments[$index] -ieq '-B') {
            $buildDirectoryArgument = $Arguments[$index + 1]
        }
        elseif ($Arguments[$index] -ieq '-S') {
            $sourceDirectoryArgument = $Arguments[$index + 1]
        }
    }
    if (-not $buildDirectoryArgument) {
        return
    }

    $buildDirectoryPath = Get-NormalizedCMakePath $buildDirectoryArgument
    $sourceDirectoryPath = Get-NormalizedCMakePath $sourceDirectoryArgument
    $projectRootPath = Get-NormalizedCMakePath $PSScriptRoot
    $projectPrefix = $projectRootPath + [System.IO.Path]::DirectorySeparatorChar
    if (-not $buildDirectoryPath.StartsWith($projectPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to repair CMake cache outside the project: $buildDirectoryPath"
    }

    $cachePath = Join-Path $buildDirectoryPath 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) {
        return
    }

    $cacheLines = Get-Content -LiteralPath $cachePath -ErrorAction Stop
    $sourceEntry = $cacheLines | Where-Object { $_ -match '^CMAKE_HOME_DIRECTORY:INTERNAL=' } | Select-Object -First 1
    $buildEntry = $cacheLines | Where-Object { $_ -match '^CMAKE_CACHEFILE_DIR:INTERNAL=' } | Select-Object -First 1
    $cachedSource = if ($sourceEntry) { $sourceEntry -replace '^CMAKE_HOME_DIRECTORY:INTERNAL=', '' } else { '' }
    $cachedBuild = if ($buildEntry) { $buildEntry -replace '^CMAKE_CACHEFILE_DIR:INTERNAL=', '' } else { '' }
    $pathComparison = if ($env:OS -eq 'Windows_NT') {
        [StringComparison]::OrdinalIgnoreCase
    } else {
        [StringComparison]::Ordinal
    }
    $sourceMismatch = $cachedSource -and -not [string]::Equals(
        (Get-NormalizedCMakePath $cachedSource),
        $sourceDirectoryPath,
        $pathComparison
    )
    $buildMismatch = $cachedBuild -and -not [string]::Equals(
        (Get-NormalizedCMakePath $cachedBuild),
        $buildDirectoryPath,
        $pathComparison
    )

    if ($sourceMismatch -or $buildMismatch) {
        Write-BuildLog -Message "Stale CMake cache detected (source='$cachedSource', build='$cachedBuild'); recreating generated build directory '$buildDirectoryPath'." -Level 'WARN ' -Stage $Stage
        Remove-Item -LiteralPath $buildDirectoryPath -Recurse -Force -ErrorAction Stop
    }
}

function Invoke-LoggedCommand {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$Stage
    )

    if (-not $Stage) {
        $Stage = if ($FilePath -match 'ctest') { 'test' }
            elseif ($FilePath -match 'cpack') { 'package' }
            elseif ($Arguments -contains '--install') { 'install' }
            elseif ($Arguments -contains '--build') { 'compile' }
            else { 'cmake' }
    }
    $script:BuildStage = $Stage
    if ([System.IO.Path]::GetFileNameWithoutExtension($FilePath) -ieq 'cmake' -and $Arguments -contains '-B') {
        Repair-StaleCMakeBuildDirectory -Arguments $Arguments -Stage $Stage
    }
    Write-BuildLog -Message ('> {0} {1}' -f $FilePath, ($Arguments -join ' ')) -Stage $Stage
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $FilePath @Arguments 2>&1 | ForEach-Object {
            $line = [string]$_
            $level = 'INFO '
            if ($line -match '(?i)(CMake Error|fatal error|errors while running CTest|error [A-Z]+\d+)') {
                $level = 'ERROR'
            }
            elseif ($line -match '(?i)(CMake Warning|warning [A-Z]+\d+)') {
                $level = 'WARN '
            }
            Write-BuildLog -Message $line -Level $level -Stage $Stage
        }
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }

    if ($exitCode -ne 0) {
        throw "$FilePath exited with code $exitCode."
    }
    Write-BuildLog -Message "Command completed successfully [exit=0]" -Level 'SUCCESS' -Stage $Stage
}

try {
    $script:BuildStage = 'build'
    Write-BuildLog -Message "audio-dsp build started; configuration=$Configuration; log=$script:LogPath" -Level 'START' -Stage 'build'

    $cmakeConfiguration = $Configuration
    $enableSanitizers = 'OFF'
    $enableThreadSanitizer = 'OFF'

    if ($Configuration -eq 'ASAN') {
        $cmakeConfiguration = 'Debug'
        $enableSanitizers = 'ON'
    }
    elseif ($Configuration -eq 'TSAN') {
        $cmakeConfiguration = 'Debug'
        $enableThreadSanitizer = 'ON'
    }

    $configureArguments = @()
    if ($Generator) {
        $configureArguments += @('-G', $Generator)
    }
    $configureArguments += @(
        '-S', $projectRoot,
        '-B', $buildDirectory,
        '-DAUDIO_DSP_BUILD_TESTS=ON',
        '-DAUDIO_DSP_BUILD_EXAMPLES=ON',
        "-DAUDIO_DSP_ENABLE_SANITIZERS=$enableSanitizers",
        "-DAUDIO_DSP_ENABLE_THREAD_SANITIZER=$enableThreadSanitizer"
    )
    Invoke-LoggedCommand -FilePath 'cmake' -Arguments $configureArguments

    $cachePath = Join-Path $buildDirectory 'CMakeCache.txt'
    $hasMultipleConfigurations = Select-String -Path $cachePath -Pattern '^CMAKE_CONFIGURATION_TYPES:STRING=.+$' -Quiet
    if (-not $hasMultipleConfigurations) {
        $configureArguments += "-DCMAKE_BUILD_TYPE=$cmakeConfiguration"
        Invoke-LoggedCommand -FilePath 'cmake' -Arguments $configureArguments
    }

    Invoke-LoggedCommand -FilePath 'cmake' -Arguments @(
        '--build', $buildDirectory,
        '--config', $cmakeConfiguration,
        '--parallel'
    )

    Invoke-LoggedCommand -FilePath 'ctest' -Arguments @(
        '--test-dir', $buildDirectory,
        '-C', $cmakeConfiguration,
        '--output-on-failure'
    )

    if ($PackageTest) {
        $installDirectory = Join-Path (Join-Path $projectRoot '.dist') $Configuration
        $cpackConfigPath = Join-Path $buildDirectory 'CPackConfig.cmake'
        $consumerSourceDirectory = Join-Path $projectRoot 'tests\package-consumer'
        $consumerBuildDirectory = Join-Path (
            Join-Path (Join-Path $projectRoot '.builds') 'package-consumer'
        ) $Configuration

        Invoke-LoggedCommand -FilePath 'cmake' -Arguments @(
            '--install', $buildDirectory,
            '--config', $cmakeConfiguration,
            '--prefix', $installDirectory
        )

        Invoke-LoggedCommand -FilePath 'cpack' -Arguments @(
            '-C', $cmakeConfiguration,
            '--config', $cpackConfigPath,
            '-B', $installDirectory
        ) -Stage 'package'

        $cpackConfig = Get-Content -LiteralPath $cpackConfigPath -Raw -ErrorAction Stop
        $packageNameMatch = [regex]::Match(
            $cpackConfig,
            'set\(CPACK_PACKAGE_FILE_NAME "([^"]+)"\)'
        )
        if (-not $packageNameMatch.Success) {
            throw "Could not determine package filename from $cpackConfigPath"
        }
        $packagePath = Join-Path $installDirectory ($packageNameMatch.Groups[1].Value + '.zip')
        if (-not (Test-Path -LiteralPath $packagePath -PathType Leaf)) {
            throw "Expected ZIP package was not created: $packagePath"
        }

        $consumerConfigureArguments = @()
        if ($Generator) {
            $consumerConfigureArguments += @('-G', $Generator)
        }
        $consumerConfigureArguments += @(
            '-U', 'audio-dsp_DIR',
            '-S', $consumerSourceDirectory,
            '-B', $consumerBuildDirectory,
            "-DCMAKE_PREFIX_PATH=$installDirectory"
        )
        Invoke-LoggedCommand -FilePath 'cmake' -Arguments $consumerConfigureArguments

        Invoke-LoggedCommand -FilePath 'cmake' -Arguments @(
            '--build', $consumerBuildDirectory,
            '--config', $cmakeConfiguration,
            '--parallel'
        )

        Invoke-LoggedCommand -FilePath 'ctest' -Arguments @(
            '--test-dir', $consumerBuildDirectory,
            '-C', $cmakeConfiguration,
            '--output-on-failure'
        )
    }

    Write-BuildLog -Message 'Build and tests completed successfully.' -Level 'SUCCESS' -Stage 'build'
    exit 0
}
catch {
    Write-BuildLog -Message $_.Exception.Message -Level 'ERROR' -Stage $script:BuildStage
    Write-BuildLog -Message 'Build finished with failure [exit=1]' -Level 'FAILED' -Stage 'build'
    exit 1
}
