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
$buildFolderName = $Configuration.ToLowerInvariant()
$buildDirectory = Join-Path $projectRoot (Join-Path '.builds' $buildFolderName)
$logDirectory = Join-Path $projectRoot '.logs'
$timestamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$logName = '{0}_build_CPU.log' -f $timestamp
$script:LogPath = Join-Path $logDirectory $logName
$collisionNumber = 1
while (Test-Path -LiteralPath $script:LogPath) {
    $logName = '{0}_build_CPU_{1:D2}.log' -f $timestamp, $collisionNumber
    $script:LogPath = Join-Path $logDirectory $logName
    $collisionNumber++
}
$script:Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

New-Item -ItemType Directory -Path $buildDirectory -Force | Out-Null
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
[System.IO.File]::WriteAllText($script:LogPath, "audio-dsp build: $Configuration`r`n", $script:Utf8NoBom)

function Write-BuildLog {
    param([string]$Message)

    Write-Host $Message
    [System.IO.File]::AppendAllText($script:LogPath, $Message + [Environment]::NewLine, $script:Utf8NoBom)
}

function Invoke-LoggedCommand {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )

    Write-BuildLog ('> {0} {1}' -f $FilePath, ($Arguments -join ' '))
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $FilePath @Arguments 2>&1 | ForEach-Object {
            $line = [string]$_
            Write-Host $line
            [System.IO.File]::AppendAllText($script:LogPath, $line + [Environment]::NewLine, $script:Utf8NoBom)
        }
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }

    if ($exitCode -ne 0) {
        throw "$FilePath exited with code $exitCode."
    }
}

try {
    Write-BuildLog "Log: $script:LogPath"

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
        $installDirectory = Join-Path $projectRoot '.dist\install'
        $consumerSourceDirectory = Join-Path $projectRoot 'tests\package_consumer'
        $consumerBuildDirectory = Join-Path $projectRoot '.builds\package-consumer'

        Invoke-LoggedCommand -FilePath 'cmake' -Arguments @(
            '--install', $buildDirectory,
            '--config', $cmakeConfiguration,
            '--prefix', $installDirectory
        )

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

    Write-BuildLog 'Build and tests completed successfully.'
    exit 0
}
catch {
    Write-BuildLog "ERROR: $_"
    exit 1
}
