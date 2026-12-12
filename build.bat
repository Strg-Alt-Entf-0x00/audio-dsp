@echo off
setlocal

set "ROOT=%~dp0"
set "BUILD_DIR=%ROOT%build"

cmake -S "%ROOT%" -B "%BUILD_DIR%" -DAUDIO_DSP_BUILD_TESTS=ON -DAUDIO_DSP_BUILD_EXAMPLES=ON
if errorlevel 1 exit /b %errorlevel%

cmake --build "%BUILD_DIR%" --config Release --parallel
if errorlevel 1 exit /b %errorlevel%

ctest --test-dir "%BUILD_DIR%" -C Release --output-on-failure
exit /b %errorlevel%
