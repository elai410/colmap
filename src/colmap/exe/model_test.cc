// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/model.h"

#include "colmap/geometry/gps.h"
#include "colmap/geometry/sim3.h"
#include "colmap/math/math.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

int RunCommand(int (*command)(int, char**), std::vector<std::string> args) {
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  return command(argv.size(), argv.data());
}

// Rotation of a model with x/y/z axes along east/north/up at the location.
Eigen::Quaterniond ECEFFromENURotation(const double lat, const double lon) {
  return Eigen::AngleAxisd(DegToRad(lon + 90), Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(DegToRad(90 - lat), Eigen::Vector3d::UnitX());
}

struct GPSBoxTestParam {
  Eigen::Quaterniond ecef_from_model_rotation;
  // Latitude/longitude/altitude offsets from the center of the GPS box, at
  // which points are outside of the enclosing box in model coordinates.
  Eigen::Vector3d outside_offset;
};

// Model with points just inside and outside of a GPS box with a size of roughly
// 11km x 8km x 100m, which is large enough for Earth's curvature to matter.
class GPSBoxTest : public ::testing::TestWithParam<GPSBoxTestParam> {
 protected:
  void SetUp() override {
    test_path_ = CreateTestDir();
    CreateDirIfNotExists(test_path_ / "input");
    CreateDirIfNotExists(test_path_ / "output");

    const GPSTransform gps_transform(GPSTransform::Ellipsoid::WGS84);
    const Eigen::Vector3d center(47.05, 8.05, 450);
    const Sim3d ecef_from_model(20.0,
                                GetParam().ecef_from_model_rotation,
                                gps_transform.EllipsoidToECEF({center})[0]);
    ecef_from_model.ToFile(test_path_ / "ecef_from_model.txt");

    Reconstruction reconstruction;
    auto AddPoint = [&](const Eigen::Vector3d& lat_lon_alt,
                        const Eigen::Vector3ub& color) {
      reconstruction.AddPoint3D(
          Inverse(ecef_from_model) *
              gps_transform.EllipsoidToECEF({lat_lon_alt})[0],
          Track(),
          color);
    };
    for (const double lat : {47.0001, 47.05, 47.0999}) {
      for (const double lon : {8.0001, 8.05, 8.0999}) {
        for (const double alt : {401.0, 499.0}) {
          AddPoint(Eigen::Vector3d(lat, lon, alt), kInsideColor);
          ++num_inside_;
        }
      }
    }
    for (int i = 0; i < 3; ++i) {
      const Eigen::Vector3d offset =
          GetParam().outside_offset.cwiseProduct(Eigen::Vector3d::Unit(i));
      AddPoint(center - offset, kOutsideColor);
      AddPoint(center + offset, kOutsideColor);
    }
    reconstruction.Write(test_path_ / "input");
  }

  void ExpectOnlyInsidePoints(const std::filesystem::path& path) const {
    Reconstruction reconstruction;
    reconstruction.Read(path);
    EXPECT_EQ(reconstruction.NumPoints3D(), num_inside_);
    for (const auto& [_, point3D] : reconstruction.Points3D()) {
      EXPECT_EQ(point3D.color, kInsideColor);
    }
  }

  const Eigen::Vector3ub kInsideColor = Eigen::Vector3ub(0, 255, 0);
  const Eigen::Vector3ub kOutsideColor = Eigen::Vector3ub(255, 0, 0);
  std::filesystem::path test_path_;
  size_t num_inside_ = 0;
};

TEST_P(GPSBoxTest, ModelCropper) {
  ASSERT_EQ(RunCommand(RunModelCropper,
                       {"model_cropper",
                        "--input_path",
                        (test_path_ / "input").string(),
                        "--output_path",
                        (test_path_ / "output").string(),
                        "--boundary",
                        "47.0,8.0,400,47.1,8.1,500",
                        "--gps_transform_path",
                        (test_path_ / "ecef_from_model.txt").string()}),
            EXIT_SUCCESS);
  ExpectOnlyInsidePoints(test_path_ / "output");
}

TEST_P(GPSBoxTest, ModelSplitter) {
  const auto tiles_path = test_path_ / "tiles.txt";
  std::ofstream(tiles_path) << "tile 47.0 8.0 400 47.1 8.1 500\n";
  ASSERT_EQ(RunCommand(RunModelSplitter,
                       {"model_splitter",
                        "--input_path",
                        (test_path_ / "input").string(),
                        "--output_path",
                        (test_path_ / "output").string(),
                        "--split_type",
                        "tiles",
                        "--split_params",
                        tiles_path.string(),
                        "--min_reg_images",
                        "0",
                        "--min_num_points",
                        "0",
                        "--gps_transform_path",
                        (test_path_ / "ecef_from_model.txt").string()}),
            EXIT_SUCCESS);
  ExpectOnlyInsidePoints(test_path_ / "output" / "tile");
}

INSTANTIATE_TEST_SUITE_P(
    ModelRotations,
    GPSBoxTest,
    ::testing::Values(
        // The box is tight if the model axes are aligned with east/north/up.
        GPSBoxTestParam{ECEFFromENURotation(47.05, 8.05),
                        Eigen::Vector3d(0.051, 0.051, 60)},
        // Otherwise, the box is at most as large as the box diagonal.
        GPSBoxTestParam{Eigen::Quaterniond::Identity(),
                        Eigen::Vector3d(0.15, 0.2, 20000)},
        GPSBoxTestParam{Eigen::Quaterniond(0.5, -0.1, 0.7, 0.3).normalized(),
                        Eigen::Vector3d(0.15, 0.2, 20000)}));

TEST(ModelCropper, GPSPointBeyondBoxCorners) {
  const auto test_path = CreateTestDir();
  CreateDirIfNotExists(test_path / "input");
  CreateDirIfNotExists(test_path / "output");
  Sim3d().ToFile(test_path / "ecef_from_model.txt");

  // The ECEF x coordinate is largest at longitude 0, which is neither at a
  // corner nor at the center of the longitude range.
  Reconstruction reconstruction;
  reconstruction.AddPoint3D(
      GPSTransform(GPSTransform::Ellipsoid::WGS84)
          .EllipsoidToECEF({Eigen::Vector3d(47.00000001, 0, 499.99)})[0],
      Track());
  reconstruction.Write(test_path / "input");

  ASSERT_EQ(RunCommand(RunModelCropper,
                       {"model_cropper",
                        "--input_path",
                        (test_path / "input").string(),
                        "--output_path",
                        (test_path / "output").string(),
                        "--boundary",
                        "47,-0.04,400,47.1,0.06,500",
                        "--gps_transform_path",
                        (test_path / "ecef_from_model.txt").string()}),
            EXIT_SUCCESS);

  Reconstruction output;
  output.Read(test_path / "output");
  EXPECT_EQ(output.NumPoints3D(), 1);
}

TEST(ModelCropper, ModelCoordinates) {
  const auto test_path = CreateTestDir();
  CreateDirIfNotExists(test_path / "input");
  CreateDirIfNotExists(test_path / "output");

  Reconstruction reconstruction;
  const Eigen::Vector3d inside(0.5, 1.5, 2.5);
  reconstruction.AddPoint3D(inside, Track());
  for (int i = 0; i < 3; ++i) {
    reconstruction.AddPoint3D(inside + Eigen::Vector3d::Unit(i), Track());
    reconstruction.AddPoint3D(inside - Eigen::Vector3d::Unit(i), Track());
  }
  reconstruction.Write(test_path / "input");

  ASSERT_EQ(RunCommand(RunModelCropper,
                       {"model_cropper",
                        "--input_path",
                        (test_path / "input").string(),
                        "--output_path",
                        (test_path / "output").string(),
                        "--boundary",
                        "0,1,2,1,2,3"}),
            EXIT_SUCCESS);

  Reconstruction output;
  output.Read(test_path / "output");
  ASSERT_EQ(output.NumPoints3D(), 1);
  EXPECT_EQ(output.Points3D().begin()->second.xyz, inside);
}

}  // namespace
}  // namespace colmap
