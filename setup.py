from setuptools import find_packages, setup

package_name = "data_bags"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="fer",
    maintainer_email="lfrecalde1@espe.edu.ec",
    description="TODO: Package description",
    license="TODO: License declaration",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "bag_data = data_bags.main:main",
            "bag_data_simulation = data_bags.main_simulation:main",
            "main_simulation = data_bags.main_simulation:main",
        ],
    },
)
