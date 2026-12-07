$env:VIRTUAL_ENV = "$PSScriptRoot\.venv"
$PY = "$env:VIRTUAL_ENV\Scripts\python.exe"

$VS2022 = "C:\Program Files\Microsoft Visual Studio\2022\Community"

# Builds with clang-cl + Ninja inside the VS 2022 environment (Windows SDK and
# MSVC libraries), so the module stays ABI-compatible with python.org Python.
# Needs only VS 2022's "C++ Clang Compiler for Windows" component.
function Build {
    if (-not $env:VCINSTALLDIR) {
        Import-Module "$VS2022\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
        Enter-VsDevShell -VsInstallPath $VS2022 -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null
    }
    $clang = "$VS2022\VC\Tools\Llvm\x64\bin\clang-cl.exe"
    $ninja = "$VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
    cmake -S $PSScriptRoot -B "$PSScriptRoot\build" -G Ninja `
        -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_CXX_COMPILER="$clang" `
        -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PY"
    if ($?) { cmake --build "$PSScriptRoot\build" }
}

# Quick g++ build of the matrix/NN scratch tests, skipping CMake and pybind11.
function FastCompile {
    $files = "matrix.cpp", "neural_net.cpp", "test.cpp" | ForEach-Object { "$PSScriptRoot\src_cpp\$_" }
    g++ -O3 -march=native -std=c++17 -mavx2 -mfma $files -o "$PSScriptRoot\test.exe" -I "$PSScriptRoot\src_cpp"
    if ($?) { & "$PSScriptRoot\test.exe" }
}

function ExportTrack   { & $PY "$PSScriptRoot\python_env\export_track.py" }
function Browser       { & $PY "$PSScriptRoot\python_env\browser.py" @args }
function GenerateTrack { & $PY "$PSScriptRoot\python_env\generate_track.py" @args }
function Train  { & "$PSScriptRoot\build\train.exe" @args }
function Watch  { & $PY "$PSScriptRoot\python_env\watch.py" @args }
function Replay { & $PY "$PSScriptRoot\python_env\replay.py" @args }
function Editor { & $PY "$PSScriptRoot\python_env\editor.py" @args }

Write-Host "NN-Racing ready. Commands: Build, FastCompile, Browser, GenerateTrack, Editor, Train, Watch, Replay" -ForegroundColor Green
