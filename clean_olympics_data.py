import pandas as pd
import numpy as np
import re
from datetime import datetime

def clean_csv(input_file, output_file=None, config=None):
    """
    Comprehensive CSV cleaning function
    
    Parameters:
    input_file (str): Path to input CSV file
    output_file (str): Path for cleaned CSV file (optional)
    config (dict): Configuration for cleaning operations
    """
    
    # Default configuration
    default_config = {
        'remove_duplicates': True,
        'handle_missing': 'drop',  # 'drop', 'fill', 'forward_fill'
        'fill_value': None,
        'standardize_text': True,
        'remove_outliers': False,
        'date_columns': [],
        'numeric_columns': [],
        'text_columns': [],
        'remove_empty_rows': True,
        'remove_empty_cols': True,
        'strip_whitespace': True
    }
    
    if config:
        default_config.update(config)
    config = default_config
    
    try:
        # Read CSV file
        print(f"Reading CSV file: {input_file}")
        df = pd.read_csv(input_file)
        print(f"Original shape: {df.shape}")
        
        # Create a copy for cleaning
        df_cleaned = df.copy()
        
        # 1. Remove completely empty rows and columns
        if config['remove_empty_rows']:
            df_cleaned = df_cleaned.dropna(how='all')
            print(f"After removing empty rows: {df_cleaned.shape}")
        
        if config['remove_empty_cols']:
            df_cleaned = df_cleaned.dropna(axis=1, how='all')
            print(f"After removing empty columns: {df_cleaned.shape}")
        
        # 2. Strip whitespace from all string columns
        if config['strip_whitespace']:
            for col in df_cleaned.select_dtypes(include=['object']).columns:
                df_cleaned[col] = df_cleaned[col].astype(str).str.strip()
                # Convert 'nan' strings back to NaN
                df_cleaned[col] = df_cleaned[col].replace('nan', np.nan)
        
        # 3. Clean column names
        df_cleaned.columns = df_cleaned.columns.str.strip()
        df_cleaned.columns = df_cleaned.columns.str.replace(r'[^\w\s]', '', regex=True)
        df_cleaned.columns = df_cleaned.columns.str.replace(r'\s+', '_', regex=True)
        df_cleaned.columns = df_cleaned.columns.str.lower()
        
        # 4. Handle duplicates
        if config['remove_duplicates']:
            initial_rows = len(df_cleaned)
            df_cleaned = df_cleaned.drop_duplicates()
            print(f"Removed {initial_rows - len(df_cleaned)} duplicate rows")
        
        # 5. Handle missing values
        if config['handle_missing'] == 'drop':
            df_cleaned = df_cleaned.dropna()
        elif config['handle_missing'] == 'fill':
            fill_val = config['fill_value'] if config['fill_value'] is not None else 0
            df_cleaned = df_cleaned.fillna(fill_val)
        elif config['handle_missing'] == 'forward_fill':
            df_cleaned = df_cleaned.fillna(method='ffill')
        
        # 6. Clean specific column types
        
        # Clean numeric columns
        for col in config['numeric_columns']:
            if col in df_cleaned.columns:
                # Remove non-numeric characters except decimal points and minus signs
                df_cleaned[col] = df_cleaned[col].astype(str).str.replace(r'[^\d.-]', '', regex=True)
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
        
        # Clean text columns
        for col in config['text_columns']:
            if col in df_cleaned.columns:
                if config['standardize_text']:
                    # Remove extra spaces, standardize case
                    df_cleaned[col] = df_cleaned[col].astype(str).str.replace(r'\s+', ' ', regex=True)
                    df_cleaned[col] = df_cleaned[col].str.title()
        
        # Clean date columns
        for col in config['date_columns']:
            if col in df_cleaned.columns:
                df_cleaned[col] = pd.to_datetime(df_cleaned[col], errors='coerce')
        
        # 7. Remove outliers (using IQR method)
        if config['remove_outliers']:
            numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                Q1 = df_cleaned[col].quantile(0.25)
                Q3 = df_cleaned[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers_mask = (df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)
                outliers_count = outliers_mask.sum()
                if outliers_count > 0:
                    print(f"Removed {outliers_count} outliers from column '{col}'")
                    df_cleaned = df_cleaned[~outliers_mask]
        
        print(f"Final cleaned shape: {df_cleaned.shape}")
        
        # Save cleaned data
        if output_file:
            df_cleaned.to_csv(output_file, index=False)
            print(f"Cleaned CSV saved to: {output_file}")
        
        return df_cleaned
        
    except Exception as e:
        print(f"Error during cleaning: {str(e)}")
        return None

def analyze_csv(df):
    """
    Analyze CSV data quality
    """
    print("\n" + "="*50)
    print("CSV DATA ANALYSIS")
    print("="*50)
    
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Missing values
    print("\nMissing Values:")
    missing = df.isnull().sum()
    for col, count in missing.items():
        if count > 0:
            print(f"  {col}: {count} ({count/len(df)*100:.1f}%)")
    
    # Data types
    print("\nData Types:")
    for col, dtype in df.dtypes.items():
        print(f"  {col}: {dtype}")
    
    # Duplicates
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate rows: {duplicates}")
    
    # Basic statistics for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print("\nNumeric Columns Summary:")
        print(df[numeric_cols].describe())

# Example usage
if __name__ == "__main__":
    # Example 1: Basic cleaning
    input_file = "your_file.csv"  # Replace with your file path
    output_file = "cleaned_file.csv"
    
    # Basic configuration
    config = {
        'remove_duplicates': True,
        'handle_missing': 'drop',  # or 'fill' or 'forward_fill'
        'standardize_text': True,
        'remove_outliers': False,
        'strip_whitespace': True,
        # Specify columns if you know them
        'numeric_columns': ['price', 'quantity', 'amount'],
        'text_columns': ['name', 'category', 'description'],
        'date_columns': ['date', 'created_at', 'updated_at']
    }
    
    # Clean the CSV
    cleaned_df = clean_csv(input_file, output_file, config)
    
    if cleaned_df is not None:
        # Analyze the cleaned data
        analyze_csv(cleaned_df)
        
        # Display first few rows
        print("\nFirst 5 rows of cleaned data:")
        print(cleaned_df.head())

# Alternative: Simple quick clean function
def quick_clean_csv(file_path):
    """
    Quick and simple CSV cleaning for basic use cases
    """
    df = pd.read_csv(file_path)
    
    # Basic cleaning operations
    df = df.drop_duplicates()  # Remove duplicates
    df = df.dropna()  # Remove rows with missing values
    
    # Clean column names
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    
    # Strip whitespace from text columns
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
    
    return df