$ErrorActionPreference = 'Stop'
$condaExe = if ($env:CONDA_EXE) { $env:CONDA_EXE } else { 'conda' }
Push-Location -LiteralPath $PSScriptRoot
try {
    Write-Host '[1/5] Looking for the bcs-rgn Conda environment...'
    $info = & $condaExe env list --json | ConvertFrom-Json
    if ($LASTEXITCODE) { throw 'Cannot list Conda environments.' }
    if ('bcs-rgn' -in ($info.envs | ForEach-Object { Split-Path $_ -Leaf })) {
        Write-Host '[2/5] Checking Python 3.10 and pip in bcs-rgn...'
        & $condaExe run -n bcs-rgn python -I -c "import sys, pip; sys.exit(sys.version_info[:2] != (3, 10))"
        if ($LASTEXITCODE) {
            Write-Host 'Installing Python 3.10 and pip...'
            & $condaExe install -n bcs-rgn -y -v python=3.10 pip
        }
    } else {
        Write-Host '[2/5] Creating bcs-rgn with Python 3.10 and pip...'
        & $condaExe create -n bcs-rgn -y -v python=3.10 pip
    }
    if ($LASTEXITCODE) { throw 'Environment installation failed.' }

    Write-Host '[3/5] Checking installed packages in bcs-rgn...'
    $json = & $condaExe run -n bcs-rgn python -I -m pip list --disable-pip-version-check --format=json
    if ($LASTEXITCODE) { throw 'Cannot read installed packages.' }
    $packages = ConvertFrom-Json -InputObject ($json -join "`n")
    $installed = @{}
    foreach ($pkg in $packages) { $installed[$pkg.name] = $pkg.version }

    $requirements = foreach ($line in Get-Content requirements.txt) {
        if ($line -like 'torch @ *') {
            if ($installed['torch'] -eq '2.5.1+cu121') {
                Write-Host 'PyTorch 2.5.1+cu121 already installed. Skipping download.'
                'torch==2.5.1+cu121'
            } else {
                $url = ($line -split ' @ ')[1]
                $wheel = [uri]::UnescapeDataString(([uri]$url).Segments[-1])
                if (Test-Path -LiteralPath $wheel) {
                    Write-Host "Verifying local $wheel..."
                    if ((Get-FileHash -LiteralPath $wheel).Hash -ne ($url -split '#sha256=')[1]) {
                        throw 'Local PyTorch wheel does not match the project SHA256.'
                    }
                    "./$wheel"
                } else {
                    Write-Host 'Using the PyTorch download from requirements.txt.'
                    $url.Replace('%2B', '+')
                }
            }
        } else {
            $line
        }
    }
    & $condaExe run --no-capture-output -n bcs-rgn python -I -u -m pip install --progress-bar on @requirements
    if ($LASTEXITCODE) { throw 'Package installation failed.' }

    Write-Host '[4/5] Checking package dependencies...'
    & $condaExe run --no-capture-output -n bcs-rgn python -I -m pip check
    if ($LASTEXITCODE) { throw 'Dependency check failed.' }

    Write-Host '[5/5] Testing imports and CUDA...'
    $test = "import torch, numpy, scipy, pandas, sklearn, joblib, threadpoolctl, matplotlib; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(), torch.ones(1, device='cuda').item())"
    & $condaExe run --no-capture-output -n bcs-rgn python -I -u -c $test
    if ($LASTEXITCODE) { throw 'Package import or CUDA test failed.' }
    Write-Host 'Setup complete. Run: conda activate bcs-rgn'
} finally {
    Pop-Location
}
