param(
    [Parameter(Position = 0)]
    [string]$Script = "jetbot_approach.py",

    [Parameter(Position = 1)]
    [ValidatePattern("^[a-z_]*$")]
    [string]$Mode = ""
)

$ErrorActionPreference = "Stop"
$projectDir = [System.IO.Path]::GetFullPath("C:\Users\tomo7\Desktop\kimstudy\IssacSim_Standalone")
$projectPrefix = $projectDir.TrimEnd("\") + "\"

if ([System.IO.Path]::IsPathRooted($Script)) {
    $candidate = [System.IO.Path]::GetFullPath($Script)
} else {
    $candidate = [System.IO.Path]::GetFullPath((Join-Path $projectDir $Script))
}

if (-not $candidate.StartsWith($projectPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "The Python file must be inside the project folder: $projectDir"
}

if ([System.IO.Path]::GetExtension($candidate) -ne ".py") {
    throw "Only .py files can be launched: $candidate"
}

if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
    throw "Python file not found: $candidate"
}

@{ script = $candidate; mode = $Mode } |
    ConvertTo-Json |
    Set-Content -LiteralPath (Join-Path $projectDir ".isaac_launch.json") -Encoding utf8

Write-Host "Selected Isaac Sim script: $candidate"
