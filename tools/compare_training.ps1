<#
Trains with the working-tree code and with a git ref (default origin/main) on
the same seeds and track, then compares training outcome and speed.

  powershell -File tools\compare_training.ps1
  powershell -File tools\compare_training.ps1 -Seeds 1,2,3,4,5,6,7,8 -Generations 200
  powershell -File tools\compare_training.ps1 -Ref 0844d4c
  powershell -File tools\compare_training.ps1 -FromBaseline track.cpp

-FromBaseline adds a third version, "partial": the working tree with the
listed src_cpp files taken from the baseline instead. It shows how much of the
difference comes from the other files' changes alone. For example,
-FromBaseline track.cpp measures everything except the raycast change.

Every version's train.exe is built here with the same clang-cl flags as the
project build, so only the source differs. Logs, genomes and results.csv go to
build\compare\.

Small numeric changes (such as a different raycast) change what every car
senses, and evolution amplifies that, so runs with the same seed diverge.
Judge the change by the averages across seeds, not by any single seed.
#>
param(
    [string]$Ref = "origin/main",
    # Strings, split on commas below: "powershell -File" passes "1,2" as one
    # string, which an [int[]] parameter would read as the number 12.
    [string[]]$Seeds = @("1", "2", "3", "4", "5"),
    [int]$Generations = 100,
    [int]$Population = 200,
    # src_cpp file names (comma-separated) to take from the baseline when
    # building the extra "partial" version. Empty: no partial version.
    [string[]]$FromBaseline = @()
)

$ErrorActionPreference = "Stop"
function Split-List([string[]]$Items) {
    @($Items | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } |
        Where-Object { $_ })
}
$Seeds = @(Split-List $Seeds | ForEach-Object { [int]$_ })
$FromBaseline = Split-List $FromBaseline
$Repo = (Resolve-Path "$PSScriptRoot\..").Path
$Work = Join-Path $Repo "build\compare"
$LogDir = Join-Path $Work "runs"
$VS2022 = "C:\Program Files\Microsoft Visual Studio\2022\Community"
$Clang = "$VS2022\VC\Tools\Llvm\x64\bin\clang-cl.exe"
$Mask = Join-Path $Repo "python_env\track_mask.bin"
$Data = Join-Path $Repo "python_env\track_data.txt"

# Sources that are not part of the train executable.
$NotTrain = @("binding.cpp", "test.cpp")

foreach ($f in $Clang, $Mask, $Data) {
    if (-not (Test-Path $f)) {
        throw "Missing $f (track files come from ExportTrack; clang-cl from VS 2022's Clang component)."
    }
}

# --- VS 2022 environment: Windows SDK + MSVC libraries for linking ----------
if (-not $env:VCINSTALLDIR) {
    # The dev shell runs vswhere.exe, which lives in the Installer folder.
    $env:PATH += ";${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer"
    Import-Module "$VS2022\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $VS2022 -SkipAutomaticLocation `
        -DevCmdArguments "-arch=x64 -host_arch=x64" 2>$null | Out-Null
}

function Build-Train([string]$SrcDir, [string]$OutDir) {
    New-Item -ItemType Directory -Force $OutDir | Out-Null
    $exe = Join-Path $OutDir "train.exe"
    Remove-Item $exe -ErrorAction SilentlyContinue
    $sources = Get-ChildItem "$SrcDir\*.cpp" |
        Where-Object { $NotTrain -notcontains $_.Name -and $_.Name -notlike "bench_*" } |
        ForEach-Object { $_.FullName }
    & $Clang /nologo /O2 /Ob2 /DNDEBUG /EHsc -std:c++17 -MD /arch:AVX2 "-I$SrcDir" `
        $sources "/Fe$exe" "/Fo$OutDir\\"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $exe)) {
        throw "Build failed for $SrcDir"
    }
    return $exe
}

function Invoke-Training([string]$Exe, [string]$Label, [int]$Seed) {
    $log = Join-Path $LogDir "$Label-seed$Seed.txt"
    $genome = Join-Path $LogDir "$Label-seed$Seed.nn"
    & $Exe --mask $Mask --data $Data --out $genome --generations $Generations `
        --population $Population --seed $Seed > $log
    if ($LASTEXITCODE -ne 0) { throw "train failed ($Label, seed $Seed); see $log" }

    $gens = @(foreach ($line in Get-Content $log) {
        if ($line -match '^\s*(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$') {
            [pscustomobject]@{
                Gen = [int]$matches[1]; Best = [double]$matches[2]
                Mean = [double]$matches[3]; Gates = [int]$matches[4]
                Laps = [int]$matches[5]
            }
        }
    })
    if ($gens.Count -eq 0) { throw "No generation lines in $log" }
    $done = Select-String -Path $log -Pattern 'Done in ([\d.]+)s' | Select-Object -First 1
    $firstLap = $gens | Where-Object { $_.Laps -gt 0 } | Select-Object -First 1
    $last = $gens[-1]

    [pscustomobject]@{
        Version     = $Label
        Seed        = $Seed
        FinalBest   = $last.Best
        PeakBest    = ($gens | Measure-Object Best -Maximum).Maximum
        FinalMean   = $last.Mean
        Gates       = $last.Gates
        Laps        = $last.Laps
        FirstLapGen = $(if ($firstLap) { $firstLap.Gen } else { $null })
        Seconds     = $(if ($done) { [double]$done.Matches[0].Groups[1].Value } else { $null })
        Log         = $log
    }
}

function Get-Stat([double[]]$Values) {
    if (-not $Values -or $Values.Count -eq 0) { return "-" }
    $mean = ($Values | Measure-Object -Average).Average
    if ($Values.Count -lt 2) { return "{0:N1}" -f $mean }
    $var = ($Values | ForEach-Object { ($_ - $mean) * ($_ - $mean) } |
        Measure-Object -Sum).Sum / ($Values.Count - 1)
    return "{0:N1} +/- {1:N1}" -f $mean, [math]::Sqrt($var)
}

# --- Build the versions ---------------------------------------------------------
if (Test-Path $Work) { Remove-Item -Recurse -Force $Work }
New-Item -ItemType Directory -Force $LogDir | Out-Null

$commit = (git -C $Repo rev-parse --short $Ref)
if ($LASTEXITCODE -ne 0) { throw "Unknown git ref '$Ref'" }
$zip = Join-Path $Work "baseline.zip"
git -C $Repo archive --format=zip -o $zip $Ref src_cpp
if ($LASTEXITCODE -ne 0) { throw "git archive failed for $Ref" }
Expand-Archive $zip -DestinationPath (Join-Path $Work "baseline-src")
$baseSrc = Join-Path $Work "baseline-src\src_cpp"

# Each version: a short label (file names, keys) and a description (summary).
$versions = @([pscustomobject]@{ Label = "baseline"; Desc = "baseline ($commit)"; Src = $baseSrc })
if ($FromBaseline.Count -gt 0) {
    # Working tree, with the listed files swapped back to the baseline's.
    $partSrc = Join-Path $Work "partial-src"
    Copy-Item (Join-Path $Repo "src_cpp") $partSrc -Recurse
    foreach ($f in $FromBaseline) {
        $from = Join-Path $baseSrc $f
        if (-not (Test-Path $from)) { throw "-FromBaseline: $f is not in $Ref's src_cpp" }
        Copy-Item $from (Join-Path $partSrc $f) -Force
    }
    $versions += [pscustomobject]@{
        Label = "partial"; Src = $partSrc
        Desc = "current, but {0} from {1}" -f ($FromBaseline -join ", "), $commit
    }
}
$versions += [pscustomobject]@{ Label = "current"; Desc = "current"; Src = (Join-Path $Repo "src_cpp") }

$exes = @{}
foreach ($v in $versions) {
    Write-Host "Building $($v.Desc)..."
    $exes[$v.Label] = Build-Train $v.Src (Join-Path $Work "$($v.Label)-bin")
}

# --- Train ----------------------------------------------------------------------
Write-Host ("Training: {0} seed(s) x {1} versions, {2} generations, population {3}" -f `
    $Seeds.Count, $versions.Count, $Generations, $Population)
$results = @()
for ($i = 0; $i -lt $Seeds.Count; $i++) {
    # Rotate which version goes first each seed (baseline, partial, current;
    # then partial, current, baseline; ...) so heat/boost doesn't favour one.
    $n = $versions.Count
    $order = @(for ($j = 0; $j -lt $n; $j++) { $versions[($i + $j) % $n].Label })
    foreach ($label in $order) {
        Write-Host ("  seed {0,-4} {1,-8}" -f $Seeds[$i], $label) -NoNewline
        $r = Invoke-Training $exes[$label] $label $Seeds[$i]
        Write-Host ("  best {0,8:N1}  laps {1}  {2:N1}s" -f $r.FinalBest, $r.Laps, $r.Seconds)
        $results += $r
    }
}
$results | Export-Csv (Join-Path $Work "results.csv") -NoTypeInformation

# --- Compare --------------------------------------------------------------------
function Get-Run([string]$Label, [int]$Seed) {
    $results | Where-Object { $_.Version -eq $Label -and $_.Seed -eq $Seed }
}
# Log lines except the last ("Done in ...", which holds the time).
function Get-LogBody($Run) { Get-Content $Run.Log | Select-Object -SkipLast 1 }

Write-Host "`nPer seed (final generation):"
$perSeed = foreach ($s in $Seeds) {
    $row = [ordered]@{ Seed = $s }
    $base = Get-Run "baseline" $s
    foreach ($v in $versions) {
        $r = Get-Run $v.Label $s
        $row["Best ($($v.Label))"] = $r.FinalBest
        $row["Secs ($($v.Label))"] = $r.Seconds
        if ($v.Label -ne "baseline") {
            $row["$($v.Label) = base?"] = $null -eq (Compare-Object (Get-LogBody $base) (Get-LogBody $r))
        }
    }
    [pscustomobject]$row
}
$perSeed | Format-Table -AutoSize | Out-String | Write-Host

Write-Host "Summary (mean +/- std dev across seeds):"
$summary = foreach ($v in $versions) {
    $rs = @($results | Where-Object { $_.Version -eq $v.Label })
    $lapped = @($rs | Where-Object { $_.FirstLapGen -ne $null })
    [pscustomobject]@{
        Version = $v.Desc
        "Final best fitness" = Get-Stat ($rs | ForEach-Object { $_.FinalBest })
        "Peak best fitness" = Get-Stat ($rs | ForEach-Object { $_.PeakBest })
        "Final mean fitness" = Get-Stat ($rs | ForEach-Object { $_.FinalMean })
        "Runs with a lap" = "{0}/{1}" -f $lapped.Count, $rs.Count
        "First lap (gen)" = Get-Stat ($lapped | ForEach-Object { $_.FirstLapGen })
        "Train time (s)" = Get-Stat ($rs | ForEach-Object { $_.Seconds })
    }
}
$summary | Format-Table -AutoSize | Out-String | Write-Host

Write-Host "Total training time (speed relative to baseline):"
$tBase = ($results | Where-Object { $_.Version -eq "baseline" } | Measure-Object Seconds -Sum).Sum
foreach ($v in $versions) {
    $t = ($results | Where-Object { $_.Version -eq $v.Label } | Measure-Object Seconds -Sum).Sum
    $speed = $(if ($t -gt 0) { "{0:N2}x" -f ($tBase / $t) } else { "-" })
    Write-Host ("  {0,-40} {1,8:N1}s  {2}" -f $v.Desc, $t, $speed)
}
Write-Host "Logs, genomes and results.csv: $Work"
