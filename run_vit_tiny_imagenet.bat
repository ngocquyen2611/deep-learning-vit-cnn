@echo off
cd /d "%~dp0"
python -m src.train --model vit --dataset tiny_imagenet --frac 100 --seed 0 %*
pause
