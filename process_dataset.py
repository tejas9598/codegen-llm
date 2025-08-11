import json
import pandas as pd
from tqdm import tqdm
import os

def load_python_codes_25k(filepath):
    """Load and process python-codes-25k dataset"""
    print("Processing python-codes-25k dataset...")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return [{'instruction': item.get('instruction', ''),
             'input': item.get('input', ''),
             'output': item.get('output', '').replace('```python\n', '').replace('\n```', '')} 
            for item in data]

def load_vezora_alpaca(filepath):
    """Load and process Vezora PyCode Alpaca dataset"""
    print("Processing Vezora PyCode Alpaca dataset...")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return [{'instruction': item.get('instruction', ''),
             'input': item.get('input', ''),
             'output': item.get('output', '').replace('```python\n', '').replace('\n```', '')}
            for item in data]

def load_parquet_files(filepath_pattern):
    """Load and process parquet files"""
    print("Processing parquet files...")
    dfs = []
    for i in range(2):
        filename = filepath_pattern.format(i)
        if os.path.exists(filename):
            df = pd.read_parquet(filename)
            dfs.append(df)
    
    if dfs:
        combined_df = pd.concat(dfs, ignore_index=True)
        return [{'instruction': row.get('prompt', ''),
                'input': '',
                'output': row.get('completion', '')}
               for _, row in combined_df.iterrows()]
    return []

def main():
    data_dir = os.path.join(os.getcwd(), 'data')
    
    # Initialize empty list for all data
    all_data = []
    
    # Process each dataset
    datasets = {
        '25k': ('python-codes-25k.json', load_python_codes_25k),
        'vezora': ('188k-Vezora-PyCode-Alpaca.json', load_vezora_alpaca),
        'parquet': ('train-{:05d}-of-00002.parquet', load_parquet_files)
    }

    for name, (filename, processor) in datasets.items():
        filepath = os.path.join(data_dir, filename)
        try:
            data = processor(filepath)
            all_data.extend(data)
            print(f"Successfully processed {name} dataset: {len(data)} examples")
        except Exception as e:
            print(f"Error processing {name} dataset: {str(e)}")

    # Remove duplicates based on output code
    unique_data = {item['output']: item for item in all_data 
                  if item['output'].strip() and len(item['output']) > 10}.values()
    
    # Save combined dataset
    output_path = 'combined_dataset.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(list(unique_data), f, indent=2)
    
    print(f"\nTotal unique examples saved: {len(unique_data)}")
    print(f"Combined dataset saved to: {output_path}")

if __name__ == "__main__":
    main()