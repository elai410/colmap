// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/model.h"

#include "colmap/scene/synthetic.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {

int ConvertModel(const std::filesystem::path& input_path,
                 const std::filesystem::path& output_path,
                 const std::string& output_type,
                 bool skip_distortion) {
  std::vector<std::string> args = {
      "model_converter",
      "--input_path",
      input_path.string(),
      "--output_path",
      output_path.string(),
      "--output_type",
      output_type,
      "--skip_distortion",
      skip_distortion ? "1" : "0",
  };
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  return RunModelConverter(argv.size(), argv.data());
}

TEST(ModelConverter, UnsupportedCameraModel) {
  const auto test_dir = CreateTestDir();

  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 2;
  synthetic_options.num_points3D = 10;
  synthetic_options.camera_model_id = OpenCVCameraModel::model_id;
  synthetic_options.camera_params = {
      1280, 1280, 512, 384, 0.05, 0.01, 0.001, 0.001};
  Reconstruction reconstruction;
  SynthesizeDataset(synthetic_options, &reconstruction);
  reconstruction.Write(test_dir);

  const std::vector<std::pair<std::string, std::filesystem::path>> exports = {
      {"NVM", test_dir / "model.nvm"},
      {"Bundler", test_dir / "model"},
      {"R3D", test_dir},
      {"CAM", test_dir},
  };
  for (const auto& [output_type, output_path] : exports) {
    SCOPED_TRACE(output_type);
    EXPECT_EQ(ConvertModel(test_dir,
                           output_path,
                           output_type,
                           /*skip_distortion=*/false),
              EXIT_FAILURE);
    EXPECT_EQ(ConvertModel(test_dir,
                           output_path,
                           output_type,
                           /*skip_distortion=*/true),
              EXIT_SUCCESS);
  }
}

}  // namespace
}  // namespace colmap
