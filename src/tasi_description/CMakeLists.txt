cmake_minimum_required(VERSION 3.8)
project(tasi_description)
find_package(ament_cmake REQUIRED)

# No code here, only files. "install" copies them to install/tasi_description/share/tasi_description/
# so other packages can find them with get_package_share_directory('tasi_description').
install(DIRECTORY models worlds DESTINATION share/${PROJECT_NAME})

ament_package()
