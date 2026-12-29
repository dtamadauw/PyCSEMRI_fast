# setup.py

from skbuild import setup

# It's good practice to read the long description from a README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="pycsemri",
    version="0.2.9", # C++ computeResidual, graphCutIterations optimizations, and runtime num_threads control
    description="A package for CSEMRI with C++ accelerated components.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    
    author="Daiki Tamada",
    author_email="dtamada@wisc.edu",
    url="https://github.com/dtamadauw/PyCSEMRI_fast",
    license="Mozilla Public License 2.0 (MPL 2.0)",
    
    # This now points to your new directory name
    packages=["pycsemri"],
    
    cmake_source_dir=".",
    
    # These dependencies correspond to the `dynamic` "dependencies" field
    install_requires=[
        "numpy<1.20; python_version == '3.6'",
        "numpy; python_version >= '3.7'",
        "scipy",
        "importlib-resources",
        "pydicom"
    ],
    
    # This corresponds to the `dynamic` "requires-python" field
    python_requires=">=3.6",
)


