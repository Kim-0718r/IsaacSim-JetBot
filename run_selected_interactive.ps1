$ErrorActionPreference = "Stop"

$projectDir = [System.IO.Path]::GetFullPath("C:\Users\tomo7\Desktop\kimstudy\IssacSim_Standalone")
$projectPrefix = $projectDir.TrimEnd("\") + "\"
$isaacRoot = "C:\Users\tomo7\Desktop\Issacsim"
$pythonBat = Join-Path $isaacRoot "python.bat"
$selectionFile = Join-Path $projectDir ".isaac_launch.json"
$mode = ""
$logFile = Join-Path $projectDir "isaac_interactive.log"

if (Test-Path -LiteralPath $selectionFile) {
    $selection = Get-Content -LiteralPath $selectionFile -Raw | ConvertFrom-Json
    $selected = $selection.script
    if ($selection.mode -match "^[a-z_]+$") { $mode = $selection.mode }
} else {
    $selected = Join-Path $projectDir "jetbot_approach.py"
}

$script = [System.IO.Path]::GetFullPath($selected)
if (-not $script.StartsWith($projectPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Selected script is outside the project folder: $script"
}
if ([System.IO.Path]::GetExtension($script) -ne ".py" -or -not (Test-Path -LiteralPath $script -PathType Leaf)) {
    throw "Selected Python file is invalid or missing: $script"
}
if (-not (Test-Path -LiteralPath $pythonBat -PathType Leaf)) {
    throw "Isaac Sim python.bat not found: $pythonBat"
}

if (Test-Path -LiteralPath $logFile) {
    $logDir = Join-Path $projectDir "isaac_logs"
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $stamp = (Get-Item -LiteralPath $logFile).LastWriteTime.ToString("yyyyMMdd_HHmmss")
    Copy-Item -LiteralPath $logFile -Destination (Join-Path $logDir "isaac_$stamp.log") -Force
}

@(
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Starting Isaac Sim in Windows interactive session"
    "Script: $script"
) | Out-File -LiteralPath $logFile -Encoding utf8 -Width 4096

$exitCode = 1
Push-Location $isaacRoot
try {
    # Redirect the child process as raw bytes through cmd.exe.  Windows
    # PowerShell's native *>> operator converts output to UTF-16, and Out-File
    # keeps the log exclusively locked for the whole simulation.  Raw cmd
    # redirection avoids both problems, so status_remote.ps1 can tail the log.
    $cmdLine = 'call "{0}" "{1}" {3} >> "{2}" 2>&1' -f $pythonBat, $script, $logFile, $mode
    & $env:ComSpec /d /s /c $cmdLine
    $exitCode = $LASTEXITCODE
} catch {
    $_ | Out-String | Add-Content -LiteralPath $logFile -Encoding utf8
    $exitCode = 1
} finally {
    Pop-Location
}

Add-Content -LiteralPath $logFile -Encoding utf8 -Value "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Isaac Sim exited with code $exitCode."
exit $exitCode
