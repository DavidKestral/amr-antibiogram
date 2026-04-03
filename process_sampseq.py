import pandas as pd
import os

def epno(l):
    """
    Decodes an integer episode key into a formatted string based on the provided SQL function logic.
    """
    try:
        l = int(l)
    except (ValueError, TypeError):
        return None

    # Extract the first part (2 digits)
    a = (l >> 25) & 0x7f
    st = str(a)
    if len(st) > 2:
        st = st[1:]
    while len(st) < 2:
        st = "0" + st

    # Extract the second part (a character)
    a = (l >> 20) & 0x1f
    b = chr(a + 65)
    st = st + b

    # Extract the third part (6 digits)
    l = l & 0xfffff
    stf = str(l)
    while len(stf) < 6:
        stf = "0" + stf

    result = st + stf
    return result

def process_sampseq(input_file, output_file):
    """
    Reads sampseq.Csv, applies the epno transformation to the 'EpisodeKey' column,
    and saves the result to a new CSV file.
    """
    if not os.path.exists(input_file):
        print(f"Error: Input file not found at {input_file}")
        return

    print(f"Reading data from {input_file}...")
    df = pd.read_csv(input_file)

    if 'EpisodeKey' not in df.columns:
        print("Error: 'EpisodeKey' column not found in the input file.")
        return

    print("Applying transformation to 'EpisodeKey' column...")
    df['decoded_episodekey'] = df['EpisodeKey'].apply(epno)

    print(f"Saving transformed data to {output_file}...")
    df.to_csv(output_file, index=False)
    print("Processing complete.")

def merge_data(microsens_file, sampseq_decoded_file, epe_file, ant_pat_file, output_file):
    """
    Merges data from multiple CSV files based on the specified join conditions.
    """
    print("Starting data merging process...")

    # Load all necessary files
    try:
        microsens = pd.read_csv(microsens_file)
        microsens.columns = microsens.columns.str.strip()
        for col in microsens.select_dtypes(include='object').columns:
            microsens[col] = microsens[col].str.strip()

        sampseq_decoded = pd.read_csv(sampseq_decoded_file)
        epe = pd.read_csv(epe_file)
        ant_pat = pd.read_csv(ant_pat_file)
    except FileNotFoundError as e:
        print(f"Error: {e.filename} not found.")
        return

    # Create join key for sampseq_decoded
    sampseq_decoded['SampSeq_key'] = sampseq_decoded['Letter'].astype(str) + sampseq_decoded['SampleSequenceNumber'].astype(str)

    # Join 1: Microsens_all → sampseq_decoded
    merged = microsens.merge(
        sampseq_decoded[['SampSeq_key', 'decoded_episodekey']],
        left_on='SampSeq',
        right_on='SampSeq_key',
        how='left'
    ).drop(columns=['SampSeq_key'])
    print(f"Step 1: Merged Microsens with sampseq_decoded. Shape: {merged.shape}")

    # Join 2: Result → epe
    # Ensure join keys are of the same type
    merged['decoded_episodekey'] = merged['decoded_episodekey'].astype(str)
    epe['Epno'] = epe['Epno'].astype(str)
    
    merged = merged.merge(
        epe[['Epno', 'Patient_no']],
        left_on='decoded_episodekey',
        right_on='Epno',
        how='left'
    ).rename(columns={'Epno': 'Episode'})
    print(f"Step 2: Merged with epe. Shape: {merged.shape}")

    # Join 3: Result → ant_pat
    merged = merged.merge(
        ant_pat[['Patient_No', 'Sex', 'Dob']],
        left_on='Patient_no',
        right_on='Patient_No',
        how='left'
    ).rename(columns={'Patient_No': 'patientkey', 'Dob': 'DOB'})
    print(f"Step 3: Merged with ant_pat. Shape: {merged.shape}")

    # Save the final merged file
    merged.to_csv(output_file, index=False)
    print(f"Merging complete. Output saved to {output_file}")
    print(f"Final shape: {merged.shape}")
    print("Columns in final file:", merged.columns.tolist())


if __name__ == "__main__":
    data_dir = 'data'
    input_csv = os.path.join(data_dir, 'sampseq.Csv')
    output_csv = os.path.join(data_dir, 'sampseq_decoded.csv')
    
    # First step: decode sampseq
    process_sampseq(input_csv, output_csv)

    # List of Microsens files to process
    microsens_files = [
        os.path.join(data_dir, 'Microsens_all.Csv'),
        os.path.join(data_dir, 'Microsens_all1.Csv'),
        os.path.join(data_dir, 'Microsens_all2.Csv'),
        os.path.join(data_dir, 'Microsens_all3.1.csv'),
    ]
    
    epe_csv = os.path.join(data_dir, 'epe.Csv')
    ant_pat_csv = os.path.join(data_dir, 'ant_pat.Csv')
    final_output_csv = os.path.join(data_dir, 'microsens_enriched.csv')

    # Clear the existing enriched file
    if os.path.exists(final_output_csv):
        os.remove(final_output_csv)

    # Process each microsens file and append to the final output
    for i, microsens_csv in enumerate(microsens_files):
        print(f"Processing {microsens_csv}...")
        temp_output_csv = os.path.join(data_dir, f'temp_enriched_{i}.csv')
        merge_data(microsens_csv, output_csv, epe_csv, ant_pat_csv, temp_output_csv)
        
        # Append to the main enriched file
        temp_df = pd.read_csv(temp_output_csv)
        temp_df.to_csv(final_output_csv, mode='a', header=not os.path.exists(final_output_csv), index=False)
        
        # Clean up temporary file
        os.remove(temp_output_csv)
        print(f"Appended results from {microsens_csv} to {final_output_csv}")

    print("All files have been processed and appended.")
