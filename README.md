# Syracuse Blight Detection

A data-driven risk assessment system for detecting and analyzing property blight in Syracuse. This project ingests property data, processes it through a risk evaluation engine, and provides visual insights through radar charts and geospatial visualization.

## Features

- **Data Ingestion**: Automated collection and loading of property datasets
- **Data Processing**: Cleaning and preparation of raw property data for analysis
- **Risk Engine**: Machine learning-based risk scoring and blight detection
- **Visualization**: Interactive radar charts and spatial analysis visualizations

## Tech Stack

- Python
- Data processing and analysis libraries
- Machine learning and statistical modeling

## Project Structure

```
.
├── data_ingestion.py      # Data collection and loading
├── data_processing.py     # Data cleaning and transformation
├── risk_engine.py         # Risk assessment and blight detection logic
├── visualize_radar.py     # Visualization and reporting
├── requirements.txt       # Project dependencies
├── .env                   # Environment configuration
├── .gitignore             # Git ignore rules
└── Reports/               # Generated analysis reports and findings
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/Task_09_Syracuse_Blight_Detection.git
cd Task_09_Syracuse_Blight_Detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
```bash
# Update .env file with your configuration
```

## Usage

1. **Data Ingestion**:
```bash
python data_ingestion.py
```

2. **Data Processing**:
```bash
python data_processing.py
```

3. **Run Risk Assessment**:
```bash
python risk_engine.py
```

4. **Generate Visualizations**:
```bash
python visualize_radar.py
```

## Reports

Analysis reports and findings are generated in the `Reports/` directory after running the pipeline.

## License

MIT License - See LICENSE file for details

## Author

Aman Keskar
