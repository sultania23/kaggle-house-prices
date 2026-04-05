import os
import zipfile
import subprocess

def download_data(competition_name, data_dir='data'):
    """
    Downloads and extracts data for a Kaggle competition using the CLI.
    Requires ~/.kaggle/kaggle.json to be set up.
    """
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    print(f"Authenticating with Kaggle CLI to download {competition_name}...")
    
    # Run Kaggle CLI command
    result = subprocess.run(
        ['.venv/bin/kaggle', 'competitions', 'download', '-c', competition_name, '-p', data_dir],
        capture_output=True, text=True
    )
    
    if result.returncode != 0:
        print("Download failed!")
        print(result.stdout)
        print(result.stderr)
        print("Please ensure your kaggle.json is placed in ~/.kaggle/ and has the correct permissions (chmod 600 ~/.kaggle/kaggle.json)")
        return
        
    print(result.stdout)
    
    # Extract downloaded zip
    zip_path = os.path.join(data_dir, f"{competition_name}.zip")
    if os.path.exists(zip_path):
        print(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("Extraction complete. Deleting zip file...")
        os.remove(zip_path)
    else:
        print(f"Warning: Zip file not found at {zip_path}. It may have downloaded as separate files.")

    print("Data download completed! Files in data directory:")
    for file in os.listdir(data_dir):
        print(f" - {file}")

if __name__ == "__main__":
    download_data("house-prices-advanced-regression-techniques")
