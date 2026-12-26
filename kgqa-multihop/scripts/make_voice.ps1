$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$jsonPath = Join-Path $root 'video\narration.json'
$outDir = Join-Path $root 'video\audio'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

Add-Type -AssemblyName System.Speech
$data = Get-Content $jsonPath -Raw -Encoding utf8 | ConvertFrom-Json

$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    22050, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)

$results = @()
foreach ($s in $data.slides) {
    $path = Join-Path $outDir ("slide_{0}.wav" -f $s.n)
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SelectVoice($data.voice)
    $synth.Rate = [int]$data.rate
    $synth.SetOutputToWaveFile($path, $fmt)
    $synth.Speak($s.text)
    $synth.Dispose()

    $bytes = (Get-Item $path).Length
    $seconds = [math]::Round(($bytes - 44) / (22050 * 2), 2)
    $results += [pscustomobject]@{ n = $s.n; seconds = $seconds; chars = $s.text.Length }
    Write-Output ("slide {0}: {1}s" -f $s.n, $seconds)
}

$total = ($results | Measure-Object -Property seconds -Sum).Sum
Write-Output ("TOTAL: {0}s" -f $total)

$results | ConvertTo-Json | Set-Content (Join-Path $root 'video\audio\durations.json') -Encoding utf8
