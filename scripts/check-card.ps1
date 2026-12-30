<#
Checks in five minutes that frugl trains right on the graphics card of a
Windows PC. In PowerShell, in the unzipped folder of frugl:

  powershell -ExecutionPolicy Bypass -File check-card.ps1

It needs nothing but the driver of the card, downloads nothing and sends
nothing. It trains three small models on the card and in frugl's interpreter and
compares every loss. One of them has 2.2 GiB of memory, more than some drivers
give in one piece. With -Chat it also downloads Qwen3-0.6B (1.5 GB) and
compares an answer of 30 tokens with the one of the processor.
In a clone of the repo it takes target\release\frugl.exe. -Frugl names another.
Every command stops at its limit.
#>
param([switch]$Chat, [string]$Frugl)
$ErrorActionPreference = 'Stop'
# A number has a point in every language of Windows.
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture

$home_ = $PSScriptRoot
if (-not (Test-Path (Join-Path $home_ 'examples'))) { $home_ = Split-Path $home_ }
if (-not $Frugl) {
  $Frugl = Join-Path $home_ 'frugl.exe'
  if (-not (Test-Path $Frugl)) { $Frugl = Join-Path $home_ 'target\release\frugl.exe' }
}
if (-not (Test-Path $Frugl)) {
  Write-Host "There is no $Frugl. Put this script into the unzipped folder of frugl"
  exit 1
}
$out = Join-Path ([IO.Path]::GetTempPath()) ('frugl-card-' + [IO.Path]::GetRandomFileName())
$null = New-Item -ItemType Directory $out
$report = Join-Path $out 'report.txt'
$script:bad = $false
$clock = [Diagnostics.Stopwatch]::StartNew()

function Say($what, $text) {
  $line = '{0,-4} {1}' -f $what, $text
  Write-Host $line
  Add-Content -Encoding UTF8 $report $line
}

# Runs frugl for at most $seconds and keeps what it prints in NAME.txt and its
# messages in NAME.err. Its input is $asked.
function Run($seconds, $name, $words, $asked = '') {
  $in = Join-Path $out "$name.in"
  Set-Content -Encoding Ascii $in $asked
  $line = ($words | ForEach-Object { if ("$_" -match '\s') { "`"$_`"" } else { "$_" } }) -join ' '
  $p = Start-Process $Frugl $line -PassThru -NoNewWindow -WorkingDirectory $home_ `
    -RedirectStandardInput $in -RedirectStandardOutput (Join-Path $out "$name.txt") `
    -RedirectStandardError (Join-Path $out "$name.err")
  # Without this line PowerShell 5 forgets the exit code.
  $null = $p.Handle
  $why = "did not end within $seconds s"
  if ($p.WaitForExit($seconds * 1000)) {
    $p.WaitForExit()
    if ($p.ExitCode -eq 0) { return $true }
    $why = "stopped with exit code $($p.ExitCode)"
  } else {
    $p.Kill()
    $p.WaitForExit()
  }
  $said = Get-Content (Join-Path $out "$name.err") -Tail 5
  if ($name -eq 'large-vulkan' -and "$said" -match 'the program takes|has no room') {
    Say '' 'large: left out, the card has too little memory for it'
    return $false
  }
  Say FAIL "$name ${why}:"
  $said | ForEach-Object { Say '' $_ }
  $script:bad = $true
  return $false
}

# Every loss has to be within 1e-4 of the interpreter's, relative to it. The
# interpreter runs $program or, if it has not the memory for it, $same.
function Losses($name, $program, $steps, $same = $program) {
  $all = foreach ($backend in 'vulkan', 'interp') {
    $log = Join-Path $out "$name-$backend.log"
    $words = 'train', $program, '--backend', $backend, '--steps', $steps, '--log', $log
    $program = $same
    if (-not (Run 90 "$name-$backend" $words)) { return }
    , @(Get-Content $log | ForEach-Object { ($_ | ConvertFrom-Json).loss })
  }
  $worst = 0.0
  for ($i = 0; $i -lt $steps; $i++) {
    $card, $right = $all[0][$i], $all[1][$i]
    # A loss that is missing or no number is as far off as can be.
    $off = [double]::PositiveInfinity
    if ($null -ne $card -and $null -ne $right) { $off = [Math]::Abs(($card - $right) / $right) }
    if (-not ($off -le $worst)) { $worst = $off }
  }
  $text = '{0}: {1} losses, the furthest is {2:0.0e+0} from the interpreter''s (at most 1e-4)' -f $name, $steps, $worst
  if ($worst -lt 1e-4) { Say PASS $text } else { Say FAIL $text; $script:bad = $true }
}

Say '' "$(& $Frugl --version), $([Environment]::OSVersion.VersionString)"
if (Get-Command Get-CimInstance -ErrorAction SilentlyContinue) {
  Get-CimInstance Win32_VideoController | ForEach-Object { Say '' "found: $($_.Name), driver $($_.DriverVersion)" }
}
Losses tiny examples/tiny/tiny.frugl 50
$said = Get-Content (Join-Path $out 'tiny-vulkan.txt'), (Join-Path $out 'tiny-vulkan.err')
$card = $said | Where-Object { $_ -match '^Vulkan step compiled.*GEMM: (.*)' } | ForEach-Object { $Matches[1] }
if (-not $card) { $card = 'none' }
Say '' "the card: $card"
$where = ''
if ("$card" -match 'llvmpipe|SwiftShader|Basic Render') { $where = ', on a driver for the processor and NOT on a card' }
Losses names examples/names/names.frugl 5
# The tiny model with a frozen table of ones in front, whose size changes no loss.
Copy-Item (Join-Path $home_ 'examples/tiny/*.txt') $out
$tiny = Get-Content -Raw (Join-Path $home_ 'examples/tiny/tiny.frugl')
foreach ($rows in 36000000, 32) {
  $text = $tiny.Replace('  param wte:', "  param big: f32[ROWS, C] = ones;`n  param wte:")
  $text = $text.Replace('var x = m.wte[idx]', 'var x = m.big[idx] + m.wte[idx]')
  $text = $text -replace 'budget +64 MiB;', 'freeze big;'
  Set-Content -Encoding Ascii (Join-Path $out "large-$rows.frugl") "const ROWS = $rows;`n$text"
}
Losses large (Join-Path $out 'large-36000000.frugl') 10 (Join-Path $out 'large-32.frugl')
if ($Chat) {
  $ask = 'chat', 'Qwen/Qwen3-0.6B', '--weights', 'q4', '--temperature', '0', '--tokens', '30', '--backend'
  $question = 'Write a Python function that adds two numbers.'
  if ((Run 900 chat-vulkan ($ask + 'vulkan') $question) -and
    (Run 900 chat-c ($ask + 'c', '--portable-gemm') $question)) {
    $a, $b = 'vulkan', 'c' | ForEach-Object { [IO.File]::ReadAllText((Join-Path $out "chat-$_.txt")) }
    if ($a -ceq $b) { Say PASS 'chat: the same answer as on the processor' }
    else { Say FAIL 'chat: another answer than on the processor'; $script:bad = $true }
  }
}
Write-Host
if ($script:bad) { Say FAIL "see $out" }
else { Say PASS "all of it in $([int]$clock.Elapsed.TotalSeconds) s$where" }
Write-Host "This script sent nothing. Please attach $report to an issue: https://github.com/ambujone/frugl/issues"
exit [int]$script:bad
