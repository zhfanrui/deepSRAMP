from setuptools import setup, find_packages

setup(
    name='deepsramp',
    version='0.2',
    packages=find_packages(),
    install_requires=[
        'torch',
        'numpy',
        'pandas',
        'scikit-learn',
        'tqdm',
        'safetensors',
        'pyfaidx',
        'mappy',
        'edlib',
    ],
    entry_points={
        'console_scripts': [
            'deepsramp = deepsramp:main'
        ]
    },
    author='Rui Fan',
    author_email='r.fan@bjmu.edu.cn',
    description='Mammalian m6A site predictor',
    license='MIT',
    url='https://github.com/zhfanrui/deepSRAMP'
)