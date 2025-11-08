from setuptools import setup, find_packages

setup(
    name='wheel_quadruped_genesis',
    version='1.0.0',
    author='EmberLuo',
    description='A wheel-quadruped locomotion simulator and reinforcement learning framework',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/EmberLuo/wheel_quadruped_genesis',
    # Include the repository root as a package so the top-level
    # `__init__.py` (which exposes convenience imports) is installed.
    # `package_dir` maps the package name to the project root (".").
    packages=['wheel_quadruped_genesis'] + find_packages(),
    package_dir={
        'wheel_quadruped_genesis': '.'
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
    python_requires='>=3.8',
    install_requires=[
        'torch>=1.4.0',
        'numpy>=1.16.4',
        'tensorboard>=2.0.0',
        'pyyaml>=5.1',
        'opencv-python>=4.1.0',
    ],
    extras_require={
        'dev': [
            'pytest>=6.0',
            'flake8>=3.9.0',
            'black>=21.5b2',
        ],
    },
)