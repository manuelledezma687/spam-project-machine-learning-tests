# Machine Learning for Testers: Train, Evaluate, and Detect Bias in AI Models

You can run the example directly after installing the dependencies. This base project includes a spam classifier application which we'll use for functional and bias testing.

## Getting Started

### Clone the Repository

```bash
git clone git@github.com:manuelledezma687/spam-project-machine-learning-tests.git
cd spam-project-machine-learning-tests
```

### Create a Virtual Environment (optional but recommended)

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Example

```bash
python example.py
```

## 🧪 Running Tests

To run all tests:

```bash
pytest
```

To run with verbose output:

```bash
pytest -vv
```