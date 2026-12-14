#pragma once

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace md_io {

/**
 * Strips leading/trailing ASCII whitespace (including carriage returns from CRLF files).
 */
inline std::string trimWhitespace(const std::string &str) {
    const size_t first = str.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const size_t last = str.find_last_not_of(" \t\r\n");
    return str.substr(first, last - first + 1);
}

/**
 * Ensures the parent directory of a target output path exists before opening the file.
 */
inline void ensureParentDirectory(const std::string &filename) {
    const std::filesystem::path parent = std::filesystem::path(filename).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
}

}  // namespace md_io

/**
 * Reads particle positions, velocities, and masses from an ASCII VTK UNSTRUCTURED_GRID file.
 */
inline void parseVTKFile(const std::string &filename,
                         std::vector<double> &positions,
                         std::vector<double> &velocities,
                         std::vector<double> &masses) {
    const std::string trimmedFilename = md_io::trimWhitespace(filename);
    std::cout << "Parsing VTK file: " << trimmedFilename << std::endl;

    std::ifstream file(trimmedFilename);
    if (!file.is_open()) {
        std::cerr << "Error opening file: " << trimmedFilename << std::endl;
        return;
    }

    std::string line;
    bool readingPoints = false;
    bool readingMasses = false;
    bool readingVelocities = false;

    while (std::getline(file, line)) {
        // Strip trailing CR in case the file uses Windows CRLF line endings
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }

        if (line.find("POINTS") != std::string::npos) {
            readingPoints = true;
            readingMasses = false;
            readingVelocities = false;
            continue;
        } else if (line.find("SCALARS m double") != std::string::npos) {
            readingPoints = false;
            readingMasses = true;
            readingVelocities = false;
            // Skip LOOKUP_TABLE line
            std::getline(file, line);
            continue;
        } else if (line.find("CELL_TYPES") != std::string::npos) {
            continue;
        } else if (line.find("VECTORS v double") != std::string::npos) {
            readingPoints = false;
            readingMasses = false;
            readingVelocities = true;
            continue;
        }

        std::istringstream iss(line);
        if (readingPoints) {
            double x = 0.0, y = 0.0, z = 0.0;
            if (iss >> x >> y >> z) {
                positions.push_back(x);
                positions.push_back(y);
                positions.push_back(z);
            }
        } else if (readingMasses) {
            double mass = 0.0;
            if (iss >> mass) {
                masses.push_back(mass);
            }
        } else if (readingVelocities) {
            double vx = 0.0, vy = 0.0, vz = 0.0;
            if (iss >> vx >> vy >> vz) {
                velocities.push_back(vx);
                velocities.push_back(vy);
                velocities.push_back(vz);
            }
        }
    }

    if (positions.empty() || velocities.empty() || masses.empty()) {
        std::cerr << "Error: Missing data in VTK file: " << trimmedFilename << std::endl;
        return;
    }
    if (positions.size() / 3 != velocities.size() / 3 || positions.size() / 3 != masses.size()) {
        std::cerr << "Error: Mismatched data sizes in VTK file: " << trimmedFilename << std::endl;
        return;
    }
}

/**
 * Parses a key-value simulation configuration file and loads the referenced initial VTK file.
 */
inline void parseConfigFile(const std::string &filename,
                            std::vector<double> &positions,
                            std::vector<double> &velocities,
                            std::vector<double> &masses,
                            double &boxSize,
                            double &cutoffRadius,
                            double &timeStepLength,
                            double &timeStepCount,
                            double &sigma,
                            double &epsilon,
                            int &printInterval,
                            int &useAcc) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }

        std::istringstream iss(line);
        std::string key;
        iss >> key;

        if (key == "initialization" && line.find("file:") != std::string::npos) {
            const std::string vtkFileName = md_io::trimWhitespace(line.substr(line.find("file:") + 5));
            parseVTKFile(vtkFileName, positions, velocities, masses);
        } else if (key == "time" && line.find("step") != std::string::npos && line.find("length:") != std::string::npos) {
            timeStepLength = std::stod(line.substr(line.find("length:") + 7));
        } else if (key == "time" && line.find("step") != std::string::npos && line.find("count:") != std::string::npos) {
            timeStepCount = std::stod(line.substr(line.find("count:") + 6));
        } else if (key == "sigma:") {
            sigma = std::stod(line.substr(line.find("sigma:") + 6));
        } else if (key == "epsilon:") {
            epsilon = std::stod(line.substr(line.find("epsilon:") + 8));
        } else if (key == "print" && line.find("interval:") != std::string::npos) {
            printInterval = std::stoi(line.substr(line.find("interval:") + 9));
        } else if (key == "box" && line.find("size:") != std::string::npos) {
            boxSize = std::stod(line.substr(line.find("size:") + 5));
        } else if (key == "cutoff" && line.find("radius:") != std::string::npos) {
            cutoffRadius = std::stod(line.substr(line.find("radius:") + 7));
        } else if (key == "acceleration:") {
            useAcc = std::stoi(line.substr(line.find("acceleration:") + 13));
        }
    }
}

/**
 * Writes particle positions, masses, and velocities from raw pointer arrays to a VTK file.
 */
inline void writeVTKFileNew(const std::string &filename,
                            const double *positions,
                            const double *velocities,
                            const double *masses,
                            int numParticles) {
    md_io::ensureParentDirectory(filename);

    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return;
    }

    file << std::fixed << std::setprecision(10);
    file << "# vtk DataFile Version 4.0\n";
    file << "hesp visualization file\n";
    file << "ASCII\n";
    file << "DATASET UNSTRUCTURED_GRID\n";
    file << "POINTS " << numParticles << " double\n";

    for (int i = 0; i < numParticles; ++i) {
        file << positions[i * 3] << " " << positions[i * 3 + 1] << " " << positions[i * 3 + 2] << "\n";
    }

    file << "CELLS 0 0\n";
    file << "CELL_TYPES 0\n";
    file << "POINT_DATA " << numParticles << "\n";
    file << "SCALARS m double\n";
    file << "LOOKUP_TABLE default\n";
    for (int i = 0; i < numParticles; ++i) {
        file << masses[i] << "\n";
    }

    file << "VECTORS v double\n";
    for (int i = 0; i < numParticles; ++i) {
        file << velocities[i * 3] << " " << velocities[i * 3 + 1] << " " << velocities[i * 3 + 2] << "\n";
    }
}

/**
 * Writes particle positions, masses, and velocities from std::vector buffers to a VTK file.
 */
inline void writeVTKFile(const std::string &filename,
                         const std::vector<double> &positions,
                         const std::vector<double> &velocities,
                         const std::vector<double> &masses) {
    writeVTKFileNew(
        filename,
        positions.data(),
        velocities.data(),
        masses.data(),
        static_cast<int>(positions.size() / 3)
    );
}
