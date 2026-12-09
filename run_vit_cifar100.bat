@echo off
cd /d "%~dp0"
python -m src.train --model vit --dataset cifar100 --frac 100 --seed 0 %*
pause
