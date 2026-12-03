# Copy the newest database backup from the VM to data\backups on this laptop.
#
#   powershell -ExecutionPolicy Bypass -File deploy\pull_backup.ps1 -VmHost <vm ip>
#
# The vectors are not copied (about 1 GB); if the VM is lost they can be rebuilt with
# make_kaggle_full_notebook.py plus update_index.py.
param(
    [Parameter(Mandatory = $true)][string]$VmHost,
    [string]$Key = "$HOME\.ssh\oracle.key",
    [string]$User = "ubuntu"
)
$ErrorActionPreference = "Stop"
$dest = Join-Path $PSScriptRoot "..\data\backups"
New-Item -ItemType Directory -Force $dest | Out-Null

$latest = ssh -i $Key "$User@$VmHost" "ls -1 ~/curius/data/backups/curius-*.db.gz 2>/dev/null | sort | tail -n 1"
if (-not $latest) { throw "No backup found on the VM in ~/curius/data/backups" }
scp -i $Key "${User}@${VmHost}:$latest" $dest
if ($LASTEXITCODE -ne 0) { throw "scp failed" }
Write-Output "Copied $latest to $((Resolve-Path $dest).Path)"
