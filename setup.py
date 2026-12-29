from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
requirements = (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines()

setup(
    name='wheel_quadruped_genesis',
    version='1.0.0',
    author='EmberLuo',
    description='Go2W locomotion training and simulation',
    long_description=(ROOT / 'README.md').read_text(encoding='utf-8'),
    long_description_content_type='text/markdown',
    url='https://github.com/EmberLuo/wheel_quadruped_genesis',
    python_requires='>=3.12,<3.13',
    packages=['wheel_quadruped_genesis', *find_packages(include=['locomotion', 'locomotion.*'])],
    package_dir={'wheel_quadruped_genesis': '.', 'locomotion': 'locomotion'},
    package_data={
        'locomotion.config': ['*.yaml'],
        'wheel_quadruped_genesis': [
            'assets/go2w_description/urdf/*.urdf',
            'assets/go2w_description/meshes/*.dae',
            'assets/go2w_description/meshes/*.stl',
            'assets/terrain/png/*.png',
        ],
    },
    install_requires=[line for line in requirements if line and not line.startswith('#')] + ['rsl_rl==1.0.2'],
    extras_require={'dev': ['pytest>=6', 'flake8>=3.9', 'black>=21.5b2']},
)
