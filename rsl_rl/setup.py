from setuptools import setup, find_packages

setup(name='rsl_rl',
      version='1.0.2',
      author='Nikita Rudin',
      author_email='rudinn@ethz.ch',
      license="BSD-3-Clause",
      packages=find_packages(),
      description='Fast and simple RL algorithms implemented in pytorch',
      python_requires='>=3.12,<3.13',
      install_requires=[
            "torch>=2.8",
            "torchvision>=0.23",
            "numpy>=1.26"
      ],
      )
