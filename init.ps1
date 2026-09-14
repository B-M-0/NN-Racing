$env:VIRTUAL_ENV = "$PSScriptRoot\.venv"
$PY = "$env:VIRTUAL_ENV\Scripts\python.exe"

function Build {
    cmake -S $PSScriptRoot -B "$PSScriptRoot\build" -DPython_EXECUTABLE="$PY"
    if ($?) { cmake --build "$PSScriptRoot\build" --config Release }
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
function Train  { & "$PSScriptRoot\build\Release\train.exe" @args }
function Watch  { & $PY "$PSScriptRoot\python_env\watch.py" @args }
function Replay { & $PY "$PSScriptRoot\python_env\replay.py" @args }
function Editor { & $PY "$PSScriptRoot\python_env\editor.py" @args }

Write-Host "NN-Racing ready. Commands: Build, FastCompile, Browser, GenerateTrack, Editor, Train, Watch, Replay" -ForegroundColor Green
