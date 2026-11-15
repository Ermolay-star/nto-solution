from glob import glob
import os

from setuptools import setup


package_name = 'irs_solution'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='NTO organizers',
    maintainer_email='organizers@example.invalid',
    description='Participant starter package for the Rover task',
    license='UNLICENSED',
    entry_points={
        'console_scripts': [
            'starter_node = irs_solution.starter_node:main',
            'planner_node = irs_solution.planner_node:main',
        ],
    },
)
