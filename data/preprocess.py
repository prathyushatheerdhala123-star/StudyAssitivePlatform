import pandas as pd
import numpy as np
import os

def prepare_dataset(raw_csv_path, output_csv_path):
    print("Checking file and loading headers...")
    
    # Just check the headers first
    header_test = pd.read_csv(raw_csv_path, nrows=1)
    
    # From your log: we see 'skill', 'skill_id', 'problem_id', 'correct'
    # We will use 'skill' as our topic name and 'problem_id' for identification
    target_cols = ['problem_id', 'skill', 'correct']
    
    print(f"Loading relevant columns: {target_cols}")
    # Low_memory=False helps with mixed types in large files
    df = pd.read_csv(raw_csv_path, usecols=target_cols, low_memory=False)
    
    # Rename 'skill' to 'skill_name' for our internal standard
    df = df.rename(columns={'skill': 'skill_name'})

    print("Cleaning data and removing empty rows...")
    # Drop rows where skill or correctness is missing
    df = df.dropna(subset=['skill_name', 'correct'])
    
    # Ensure 'correct' is numeric (sometimes there's junk in the data)
    df['correct'] = pd.to_numeric(df['correct'], errors='coerce')
    df = df.dropna(subset=['correct'])

    print("Calculating problem difficulty...")
    stats = df.groupby(['problem_id', 'skill_name']).agg(
        attempts=('correct', 'count'),
        success=('correct', 'mean')
    ).reset_index()

    # Only keep problems with at least 5 attempts for accuracy
    stats = stats[stats['attempts'] >= 5]

    # Assign difficulty labels
    conditions = [ (stats['success'] >= 0.7), (stats['success'] >= 0.4), (stats['success'] < 0.4) ]
    stats['difficulty'] = np.select(conditions, ['Easy', 'Medium', 'Hard'], default='Medium')

    # To keep it fast, let's take the 10 most common skills
    top_skills = stats['skill_name'].value_counts().head(10).index
    final_df = stats[stats['skill_name'].isin(top_skills)].copy()

    print("Generating UI-friendly columns...")
    # FIX: Explicitly convert everything to string to avoid the UFuncNoLoopError
    final_df['skill_name'] = final_df['skill_name'].astype(str)
    final_df['problem_id'] = final_df['problem_id'].astype(str)
    
    final_df['question_text'] = (
        "Solve this " + final_df['difficulty'] + 
        " level problem on " + final_df['skill_name'] + 
        " (ID: " + final_df['problem_id'] + ")"
    )
    
    # Set default options for the prototype
    final_df['options'] = '[ "Option A", "Option B", "Option C", "Option D"]'
    final_df['correct_option'] = "Option A"

    final_df.to_csv(output_csv_path, index=False)
    print(f"✅ Success! Cleaned data saved to: {output_csv_path}")

if __name__ == "__main__":
    base_dir = r"D:\Prathyusha\IARE\2nd Year\IV Sem\Project Review\study_rl_project"
    input_file = os.path.join(base_dir, "data", "raw_assistments_2012.csv")
    output_file = os.path.join(base_dir, "data", "questions.csv")
    
    prepare_dataset(input_file, output_file)