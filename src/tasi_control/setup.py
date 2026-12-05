from setuptools import setup

package_name = 'tasi_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Heading controllers for the AMR: PID vs fuzzy logic vs neural network.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'pid = tasi_control.pid_controller:main',
            'fuzzy = tasi_control.fuzzy_controller:main',
            'collect = tasi_control.collect_data:main',
            'nn = tasi_control.nn_controller:main',
        ],
    },
)
