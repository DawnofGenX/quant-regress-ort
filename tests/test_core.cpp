#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "qort/dataset.hpp"
#include "qort/json.hpp"
#include "qort/metrics.hpp"
#include "qort/sha256.hpp"

namespace {

bool approx(double a, double b, double tol = 1e-6) { return std::abs(a - b) <= tol; }

void test_sha256_nist() {
  assert(qort::Sha256::digest_hex("") ==
         "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  assert(qort::Sha256::digest_hex("abc") ==
         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  std::string long_msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  assert(qort::Sha256::digest_hex(long_msg) ==
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

void test_softmax_kl_js() {
  std::vector<float> l1 = {1000.0f, 1001.0f, 1002.0f};
  std::vector<float> l2 = {0.0f, 1.0f, 2.0f};
  auto p1 = qort::softmax_logsumexp(l1);
  auto p2 = qort::softmax_logsumexp(l2);
  double sum = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    assert(approx(p1[i], p2[i], 1e-9));
    sum += p1[i];
  }
  assert(approx(sum, 1.0, 1e-9));
  assert(approx(qort::kl_divergence(p1, p2), 0.0, 1e-9));
  assert(approx(qort::js_divergence(p1, p2), 0.0, 1e-9));

  std::vector<double> qa = {0.9, 0.1};
  std::vector<double> qb = {0.1, 0.9};
  assert(qort::kl_divergence(qa, qb) > 1.0);
  double js = qort::js_divergence(qa, qb);
  assert(js > 0.0 && js <= std::log(2.0) + 1e-9);
  assert(qort::argmax(l1) == 2);
  assert(approx(qort::top1_margin(l1), 1.0, 1e-6));
}

void test_action_metrics() {
  std::vector<float> a = {1.0f, 2.0f, 3.0f, 0.0f, 0.5f, -0.5f, 1.0f};
  std::vector<float> b = {1.1f, 1.8f, 3.0f, 0.1f, 0.5f, -0.4f, -0.2f};
  assert(approx(qort::l1_mae(a, b), (0.1 + 0.2 + 0.0 + 0.1 + 0.0 + 0.1 + 1.2) / 7.0, 1e-5));
  assert(approx(qort::linf_max_abs(a, b), 1.2, 1e-5));
  assert(approx(qort::slice_mae(a, b, 0, 3), 0.1, 1e-5));
  assert(approx(qort::slice_mae(a, b, 3, 3), 0.2 / 3.0, 1e-5));
  assert(!qort::action_within_eps(a, b, 0.05));
  assert(qort::action_within_eps(a, a, 0.0));
  assert(qort::gripper_sign_flip(1.0f, -0.2f));
  assert(!qort::gripper_sign_flip(0.8f, 0.1f));
  assert(approx(qort::cosine_similarity(a, a), 1.0, 1e-9));
}

void test_json_and_percentiles() {
  auto v = qort::parse_json("{\"id\":\"a\\\"b\\n\",\"x\":[1,2.5e1,true,null]}");
  assert(v.find("id")->as_string() == "a\"b\n");
  assert(approx(v.find("x")->as_array()[1].as_number(), 25.0));
  assert(v.find("x")->as_array()[2].as_bool() == true);
  assert(v.find("x")->as_array()[3].is_null());
  assert(qort::json_escape("hi\t\"x\"") == "\"hi\\t\\\"x\\\"\"");

  std::vector<double> lat = {10.0, 20.0, 30.0, 40.0, 50.0};
  assert(approx(qort::percentile(lat, 0.0), 10.0));
  assert(approx(qort::percentile(lat, 50.0), 30.0));
  assert(approx(qort::percentile(lat, 100.0), 50.0));
}

void test_bin_tensor_loader() {
  auto tmp = std::filesystem::temp_directory_path() / "qort_test_vec.bin";
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  {
    std::ofstream out(tmp, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * 4));
  }
  auto td = qort::load_tensor_file("x", tmp.string(), qort::TensorDType::Float32, {1, 4});
  assert(td.bytes.size() == 16);
  std::filesystem::remove(tmp);
}

}  // namespace

int main() {
  test_sha256_nist();
  test_softmax_kl_js();
  test_action_metrics();
  test_json_and_percentiles();
  test_bin_tensor_loader();
  std::cout << "All qort_tests passed!\n";
  return 0;
}
