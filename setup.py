from setuptools import setup, find_packages

setup(
    name="geolift",
    version="1.0.0",
    description="Pure Python port of the R GeoLift package by Meta",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "pandas>=1.3",
        "numpy>=1.21",
        "scipy>=1.7",
        "scikit-learn>=1.0",
        "cvxpy>=1.2",
        "matplotlib>=3.4",
        "tqdm>=4.62",
        "joblib>=1.1",
    ],
)
