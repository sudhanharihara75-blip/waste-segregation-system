@echo off
echo Initializing Git repository...
git init
git remote add origin https://github.com/sudhanharihara75-blip/waste-segregation-system.git
git add .
git commit -m "Initial commit: Waste Segregation System with Green AI"
git branch -M main
echo.
echo Attempting to push to GitHub...
echo Note: This may require you to log in to GitHub in the popup window.
git push -u origin main
echo.
echo Done! If you saw errors, make sure Git is installed and you have permissions.
pause
