"""
funasr-enhanced — Package Setup
Industrial-Grade ASR Agent with Streaming, Diarization & LLM Correction
"""

from pathlib import Path
from setuptools import setup, find_packages

# Read README for long description
README = Path(__file__).parent / "README.md"
LONG_DESCRIPTION = README.read_text(encoding="utf-8") if README.exists() else ""

# Read requirements
REQUIREMENTS = Path(__file__).parent / "requirements.txt"
INSTALL_REQUIRES = []
if REQUIREMENTS.exists():
    INSTALL_REQUIRES = [
        line.strip()
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="funasr-enhanced",
    version="1.0.0",
    description="Industrial-Grade ASR Agent with Streaming, Diarization & LLM Correction",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author="funasr-enhanced contributors",
    url="https://github.com/yourusername/funasr-enhanced",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/funasr-enhanced/issues",
        "Source": "https://github.com/yourusername/funasr-enhanced",
        "Documentation": "https://github.com/yourusername/funasr-enhanced/blob/main/README.md",
    },
    license="MIT",
    packages=find_packages(exclude=["tests.*", "tests"]),
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
    extras_require={
        "dev": ["pytest>=8.2.0", "pytest-asyncio>=0.23.0"],
        "gpu": ["faiss-gpu>=1.7.2"],
    },
    entry_points={
        "console_scripts": [
            "funasr-enhanced=agent.main:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
        "Natural Language :: English",
    ],
    keywords="asr speech-recognition whisper paraformer diarization llm",
    zip_safe=False,
    include_package_data=True,
)
