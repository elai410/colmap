// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/model.h"

#include "colmap/scene/reconstruction.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

int MergeModels(const Reconstruction& reconstruction1,
                const Reconstruction& reconstruction2,
                const std::filesystem::path& test_path) {
  const auto input_path1 = test_path / "input1";
  const auto input_path2 = test_path / "input2";
  const auto output_path = test_path / "output";
  for (const auto& path : {input_path1, input_path2, output_path}) {
    CreateDirIfNotExists(path);
  }
  reconstruction1.Write(input_path1);
  reconstruction2.Write(input_path2);

  std::vector<std::string> args = {
      "model_merger",
      "--input_path1",
      input_path1.string(),
      "--input_path2",
      input_path2.string(),
      "--output_path",
      output_path.string(),
  };
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  return RunModelMerger(argv.size(), argv.data());
}

TEST(ModelMerger, Nominal) {
  const auto test_path = CreateTestDir();
  Reconstruction reconstruction;
  SynthesizeDataset(SyntheticDatasetOptions(), &reconstruction);
  Reconstruction reconstruction1 = reconstruction;
  reconstruction1.DeRegisterFrame(reconstruction.RegFrameIds().front());
  Reconstruction reconstruction2 = reconstruction;
  reconstruction2.DeRegisterFrame(reconstruction.RegFrameIds().back());

  EXPECT_EQ(MergeModels(reconstruction1, reconstruction2, test_path),
            EXIT_SUCCESS);

  Reconstruction merged_reconstruction;
  merged_reconstruction.Read(test_path / "output");
  EXPECT_EQ(merged_reconstruction.NumRegImages(),
            reconstruction.NumRegImages());
}

TEST(ModelMerger, FailsWithoutOutput) {
  const auto test_path = CreateTestDir();
  Reconstruction reconstruction1;
  SynthesizeDataset(SyntheticDatasetOptions(), &reconstruction1);
  Reconstruction reconstruction2 = reconstruction1;
  // The same image id refers to different images in the two models.
  reconstruction2.Image(reconstruction2.RegImageIds().front())
      .SetName("other_image.png");

  EXPECT_EQ(MergeModels(reconstruction1, reconstruction2, test_path),
            EXIT_FAILURE);
  EXPECT_TRUE(GetRecursiveFileList(test_path / "output").empty());
}

}  // namespace
}  // namespace colmap
