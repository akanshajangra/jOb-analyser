# Data Sources

## Download Instructions

### 1. LinkedIn Job Postings 2023 (Primary Dataset)
- Go to: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings
- Download the dataset
- Place these files in `data/raw/`:
  - `job_postings.csv`
  - `companies.csv`

### 2. Auto-generated files (do not create manually)
After running the notebooks in order, these will be created in `data/processed/`:
- `india_jobs_raw.csv` — filtered India data roles
- `india_jobs_clean.csv` — cleaned and feature-engineered dataset
- `jobs.db` — SQLite database
- `skills_matrix.csv` — NLP skill extraction output

## Dataset Schema

### job_postings.csv (key columns)
| Column | Description |
|--------|-------------|
| job_id | Unique job identifier |
| title | Job title |
| description | Full job description text |
| location | City, State, Country |
| formatted_experience_level | Entry level / Mid-Senior / Director |
| formatted_work_type | Full-time / Part-time / Contract |
| remote_allowed | Boolean — remote eligible |
| med_salary | Median salary (if disclosed) |
| min_salary | Minimum salary |
| max_salary | Maximum salary |
| pay_period | HOURLY / MONTHLY / YEARLY |
| currency | USD / INR / other |
| skills_desc | Required skills text |
| company_id | FK to companies.csv |

### companies.csv (key columns)
| Column | Description |
|--------|-------------|
| company_id | Unique company identifier |
| name | Company name |
| company_size | 1=1-10, 2=11-50, 3=51-200, 4=201-500, 5=501-1000, 6=1001-5000, 7=5001-10000, 8=10000+ |
| country | Company HQ country code |
| city | Company HQ city |

## License
LinkedIn data is for educational and research purposes only.
