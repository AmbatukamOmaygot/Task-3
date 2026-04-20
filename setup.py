import sys
from distutils.core import setup
from distutils.extension import Extension
from Cython.Build import cythonize
import numpy as np

if sys.platform == 'win32':
    compile_args = ['/openmp']
    link_args = []
else:
    compile_args = ['-fopenmp']
    link_args = ['-lomp']

extensions = [
    Extension("verlet_cython",
              ["verlet_cython.pyx"],
              extra_compile_args=compile_args,
              extra_link_args=link_args,
              include_dirs=[np.get_include()])
]

setup(
    name="verlet_cython",
    ext_modules=cythonize(extensions) 
)