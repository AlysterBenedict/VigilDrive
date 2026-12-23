param(
  [ValidateSet("dev", "build", "preview")]
  [string]$Command = "dev"
)

$ErrorActionPreference = "Stop"
$nodeDir = "C:\Users\bened\tools\node-v24.22.1"

if ((Test-Path $nodeDir) -and (($env:PATH -split ";") -notcontains $nodeDir)) {
  $env:PATH = "$nodeDir;" + $env:PATH
}

Push-Location (Join-Path $PSScriptRoot "frontend")
try {
  switch ($Command) {
    "dev"     { npm run dev -- --host 127.0.0.1 --port 5173 }
    "build"   { npm run build }
    "preview" { npm run preview -- --host 127.0.0.1 --port 4173 }
  }
} finally {
  Pop-Location
}
