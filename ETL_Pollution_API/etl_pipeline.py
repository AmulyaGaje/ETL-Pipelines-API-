from extract import extract_all_cities          
from transform import transform_all_raw_files
from load import load_air_quality
import etl_analysis

def run_full_pipeline():
    # 1) Extract (saves files under data/raw/)
    print("-> Extract")
    extract_all_cities   

    # 2) Transform (reads data/raw/, returns path to staged CSV)
    print("-> Transform")
    csv_path = transform_all_raw_files()   

    # 3) Load (reads staged CSV and inserts into Supabase)
    print("-> Load")
    inserted = load_air_quality(str(csv_path))
    print(f"Inserted rows: {inserted}")

    # 4) Analysis
    print("-> Analyze")
    print()
    etl_analysis.main()
    print()


if __name__ == "__main__":
    run_full_pipeline()
