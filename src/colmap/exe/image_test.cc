// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/image.h"

#include "colmap/scene/database.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(ImageRegistrator, Nominal) {
  const auto test_path = CreateTestDir();
  const auto database_path = test_path / "database.db";
  auto database = Database::Open(database_path);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 100;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());
  database.reset();

  ASSERT_EQ(reconstruction.NumRegImages(), 3);
  reconstruction.DeRegisterFrame(reconstruction.RegFrameIds().back());
  ASSERT_EQ(reconstruction.NumRegImages(), 2);

  const auto input_path = test_path / "input";
  const auto output_path = test_path / "output";
  CreateDirIfNotExists(input_path);
  CreateDirIfNotExists(output_path);
  reconstruction.Write(input_path);

  std::vector<std::string> args = {
      "image_registrator",
      "--database_path",
      database_path.string(),
      "--input_path",
      input_path.string(),
      "--output_path",
      output_path.string(),
  };
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }

  EXPECT_EQ(RunImageRegistrator(argv.size(), argv.data()), EXIT_SUCCESS);

  Reconstruction output_reconstruction;
  output_reconstruction.Read(output_path);
  EXPECT_EQ(output_reconstruction.NumRegImages(), 3);
}

TEST(ImageRegistrator, RegistersImageWithDisconnectedRegisteredImage) {
  const auto test_path = CreateTestDir();
  const auto database_path = test_path / "database.db";
  auto database = Database::Open(database_path);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 100;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  ASSERT_EQ(reconstruction.NumRegImages(), 3);
  const auto image_ids = reconstruction.RegImageIds();
  const image_t disconnected_image_id = image_ids.front();
  for (const image_t image_id : image_ids) {
    if (image_id != disconnected_image_id) {
      database->DeleteTwoViewGeometry(disconnected_image_id, image_id);
    }
  }
  database.reset();

  const image_t image_to_register_id = image_ids.back();
  reconstruction.DeRegisterFrame(
      reconstruction.Image(image_to_register_id).FrameId());
  ASSERT_EQ(reconstruction.NumRegImages(), 2);

  const auto input_path = test_path / "input";
  const auto output_path = test_path / "output";
  CreateDirIfNotExists(input_path);
  CreateDirIfNotExists(output_path);
  reconstruction.Write(input_path);

  const auto image_list_path = test_path / "image-list.txt";
  {
    std::ofstream image_list_file(image_list_path);
    image_list_file << reconstruction.Image(image_to_register_id).Name()
                    << '\n';
  }

  std::vector<std::string> args = {
      "image_registrator",
      "--database_path",
      database_path.string(),
      "--input_path",
      input_path.string(),
      "--output_path",
      output_path.string(),
      "--Mapper.image_list_path",
      image_list_path.string(),
  };
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }

  EXPECT_EQ(RunImageRegistrator(argv.size(), argv.data()), EXIT_SUCCESS);

  Reconstruction output_reconstruction;
  output_reconstruction.Read(output_path);
  EXPECT_EQ(output_reconstruction.NumRegImages(), 3);
  EXPECT_TRUE(output_reconstruction.Image(image_to_register_id).HasPose());
}

TEST(ImageUndistorter, ImageList) {
  const auto test_path = CreateTestDir();
  const auto image_path = test_path / "images";
  const auto input_path = test_path / "input";
  const auto image_list_path = test_path / "image_list.txt";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(input_path);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 10;
  synthetic_options.camera_width = 32;
  synthetic_options.camera_height = 24;
  SynthesizeDataset(synthetic_options, &reconstruction);
  reconstruction.Write(input_path);
  for (const auto& [_, image] : reconstruction.Images()) {
    ASSERT_TRUE(
        Bitmap(32, 24, /*as_rgb=*/true).Write(image_path / image.Name()));
  }

  const auto run_undistorter = [&](const std::string& output_type,
                                   const std::vector<std::string>& image_names,
                                   const std::filesystem::path& output_path) {
    std::ofstream image_list(image_list_path, std::ios::trunc);
    for (const auto& image_name : image_names) {
      image_list << image_name << '\n';
    }
    image_list.close();
    std::vector<std::string> args = {
        "image_undistorter",
        "--image_path",
        image_path.string(),
        "--input_path",
        input_path.string(),
        "--output_path",
        output_path.string(),
        "--output_type",
        output_type,
        "--image_list_path",
        image_list_path.string(),
    };
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& arg : args) {
      argv.push_back(arg.data());
    }
    return RunImageUndistorter(argv.size(), argv.data());
  };

  const std::string listed_name =
      reconstruction.Image(reconstruction.RegImageIds().front()).Name();

  // Unknown images are skipped, as long as there is an image to undistort.
  const auto output_path = test_path / "listed";
  EXPECT_EQ(
      run_undistorter("COLMAP", {"unknown.png", listed_name}, output_path),
      EXIT_SUCCESS);
  EXPECT_THAT(GetRecursiveFileList(output_path / "images"),
              testing::ElementsAre(output_path / "images" / listed_name));

  // Must fail instead of undistorting all images.
  const std::vector<std::vector<std::string>> unmatched_lists = {
      {"unknown.png"}, {}};
  for (const auto& image_names : unmatched_lists) {
    const auto unmatched_path = test_path / "unmatched";
    EXPECT_EQ(run_undistorter("COLMAP", image_names, unmatched_path),
              EXIT_FAILURE);
    EXPECT_FALSE(ExistsPath(unmatched_path / "images"));
  }
  for (const std::string output_type : {"PMVS", "CMP-MVS"}) {
    const auto unsupported_path = test_path / output_type;
    EXPECT_EQ(run_undistorter(output_type, {listed_name}, unsupported_path),
              EXIT_FAILURE);
    EXPECT_FALSE(ExistsPath(unsupported_path));
  }
}

}  // namespace
}  // namespace colmap
