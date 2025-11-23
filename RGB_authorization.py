import os
import re
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import chardet

TASK_LIST = [
    {
        "name": "Green",
        "image_dir": r"C:\Users\ichan\OneDrive\Desktop\image_data\G",
        "data_file": r"C:\Users\ichan\OneDrive\Desktop\Green.csv"
    },
    {
        "name": "Yellow",
        "image_dir": r"C:\Users\ichan\OneDrive\Desktop\image_data\Y",
        "data_file": r"C:\Users\ichan\OneDrive\Desktop\Yellow.csv"
    },
    {
        "name": "Orange",
        "image_dir": r"C:\Users\ichan\OneDrive\Desktop\image_data\O",
        "data_file": r"C:\Users\ichan\OneDrive\Desktop\Orange.csv"
    }
]

OUTPUT_PATH = r"C:\Users\ichan\OneDrive\Desktop\Persimmon_Final_Result.csv"
BACKGROUND_THRESHOLD = 100  

def process_sample_folders(root_dir):
    if not os.path.exists(root_dir):
        print(f"error can't find file '{root_dir}'")
        return pd.DataFrame()

    processed_results = []
    subfolders = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    print("processing")

    for folder_name in subfolders:
        folder_path = os.path.join(root_dir, folder_name)
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        sample_r_values = []
        sample_g_values = []
        sample_b_values = []

        for file in image_files:
            img_path = os.path.join(folder_path, file)
            im = Image.open(img_path)
            im_resized = im.resize((im.width // 5, im.height // 5))
            rgb_arr = np.array(im_resized.convert("RGB"))
            gray_arr = np.array(im_resized.convert("L"))
            mask = gray_arr >= BACKGROUND_THRESHOLD
            valid_pixels = rgb_arr[mask]

            if valid_pixels.size > 0:
                r, g, b = valid_pixels.mean(axis=0)
                sample_r_values.append(r)
                sample_g_values.append(g)
                sample_b_values.append(b)

        if sample_r_values:
            final_r = np.mean(sample_r_values)
            final_g = np.mean(sample_g_values)
            final_b = np.mean(sample_b_values)
            sample_id = int(re.findall(r'\d+', folder_name)[0])
            processed_results.append({
                'Sample_ID': sample_id,
                'R_avg': final_r,
                'G_avg': final_g,
                'B_avg': final_b,
                'Image_Count': len(sample_r_values)
            })

    df_results = pd.DataFrame(processed_results)
    return df_results

def load_excel_data(csv_path):
    try:
        with open(csv_path, 'rb') as f:
            raw = f.read()
        result = chardet.detect(raw)
        encoding = result['encoding']
        print(f"detected encoding: {encoding}")
        df = pd.read_csv(csv_path, encoding=encoding)
        df.columns = [c.strip() for c in df.columns]
        if 'Sample_ID' in df.columns:
            df = df.dropna(subset=['Sample_ID'])
            df['Sample_ID'] = df['Sample_ID'].astype(int)
            return df
        else:
            print("no column")
            return pd.DataFrame()
    except Exception as e:
        print(f"error to read: {e}")
        return pd.DataFrame()

all_data = []

for task in TASK_LIST:
    print(f"starting task: {task['name']}")
    df_images = process_sample_folders(task['image_dir'])
    if df_images.empty:
        print("error")
        continue

    df_lab = load_excel_data(task['data_file'])
    if df_lab.empty:
        print("can't load")
        continue

    merged_df = pd.merge(df_images, df_lab, on='Sample_ID', how='inner')
    merged_df['Category'] = task['name']
    print(f"{len(merged_df)} match on")
    all_data.append(merged_df)

if all_data:
    final_df = pd.concat(all_data, ignore_index=True)
    final_df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print("success")
    print(f"location: {OUTPUT_PATH}")
    print(final_df.head())

    plt.figure(figsize=(10, 6))
    for cat in final_df['Category'].unique():
        subset = final_df[final_df['Category'] == cat]
        plt.scatter(subset['R_avg'], subset['Brix'], label=cat)
    plt.xlabel('Average Red (R)')
    plt.ylabel('Brix')
    plt.title('R Value vs Brix Correlation')
    plt.legend()
    plt.grid(True)
    plt.show()
else:
    print("one more time dude")
