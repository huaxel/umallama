// This file doesn't use ggml-base, so that it can be built into its own shared library. Errors are returned to the caller.
#include "ggml-vulkan-shaderc.h"

#include <shaderc/shaderc.hpp>
#ifdef GGML_VULKAN_VALIDATE
#include <spirv-tools/libspirv.h>
#endif

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

class shader_includer : public shaderc::CompileOptions::IncluderInterface {
public:
    shader_includer(const char * epilogue, size_t size) : epilogue(epilogue), epilogue_size(size) {}

private:
    const char * epilogue;
    size_t epilogue_size;

    struct include_result : shaderc_include_result {
        std::string name;
    };

    shaderc_include_result * GetInclude(const char * name, shaderc_include_type, const char *, size_t) override {
        auto * result = new include_result{};
        if (epilogue_size && strcmp(name, "epilogue.glsl") == 0) {
            result->content = epilogue;
            result->content_length = epilogue_size;
        } else {
            result->content = ggml_vk_embedded_shader_source(name, &result->content_length);
        }
        if (result->content) {
            result->name = name;
        } else {
            result->content = "shader source not embedded";
            result->content_length = strlen(result->content);
        }
        result->source_name = result->name.c_str();
        result->source_name_length = result->name.size();
        return result;
    }

    void ReleaseInclude(shaderc_include_result * result) override {
        delete static_cast<include_result *>(result);
    }
};

shaderc::SpvCompilationResult compile_variant(size_t size, const char * data, bool optimize, std::string & error,
                                      const char * epilogue, size_t epilogue_size, size_t n_slots) {
    // The generator writes a header line followed by one NAME=VALUE macro per line.
    std::istringstream recipe(std::string(data, size));
    std::string name, filename;
    bool spv16;
    if (!(recipe >> name >> filename >> spv16)) {
        error = "invalid shader recipe";
        return {};
    }
    recipe.ignore(1, '\n');

    size_t source_size;
    const char * source = ggml_vk_embedded_shader_source(filename.c_str(), &source_size);
    if (!source) {
        error = "shader source " + filename + " is not embedded";
        return {};
    }

    static const shaderc::Compiler compiler;
    if (!compiler.IsValid()) {
        error = "Shaderc failed to initialize";
        return {};
    }
    shaderc::CompileOptions options;
    options.SetTargetEnvironment(shaderc_target_env_vulkan, spv16 ? shaderc_env_version_vulkan_1_3 : shaderc_env_version_vulkan_1_2);
    options.SetTargetSpirv(spv16 ? shaderc_spirv_version_1_6 : shaderc_spirv_version_1_5);
    // spirv-opt workarounds for CM1 (#10734), BF16 (#15344), RoPE (#16860), and SPV_VALVE_mixed_float_dot_product.
    if (optimize && name.find("_cm1") == std::string::npos && name.find("bf16") == std::string::npos &&
        name.find("rope") == std::string::npos && name.find("_dot2") == std::string::npos &&
        name.find("mul_mm_id_glu") == std::string::npos && name.find("mul_mm_id_down") == std::string::npos &&
        name.find("coopmat_layout_check") == std::string::npos) {
        options.SetOptimizationLevel(shaderc_optimization_level_performance);
    }
#ifdef GGML_VULKAN_SHADER_DEBUG_INFO
    options.SetGenerateDebugInfo();
#endif
    options.SetIncluder(std::make_unique<shader_includer>(epilogue, epilogue_size));
    for (std::string line; std::getline(recipe, line);) {
        size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0) {
            error = "invalid macro in shader recipe " + name + ": " + line;
            return {};
        }
        options.AddMacroDefinition(line.substr(0, eq), line.substr(eq + 1));
    }

    std::string fused_source;
    if (epilogue_size) {
        options.AddMacroDefinition("EPILOGUE", "1");
        options.AddMacroDefinition("EPILOGUE_NUM_SLOTS", std::to_string(n_slots));
        // Catch anchors that would silently discard the generated epilogue.
        fused_source.assign(source, source_size);
        fused_source += "\n#ifndef STORE_HOOK_INCLUDED\n#error missing store hook\n#endif\n";
        source = fused_source.data();
        source_size = fused_source.size();
    }

    auto result = compiler.CompileGlslToSpv(source, source_size, shaderc_compute_shader, filename.c_str(), options);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
        error = "Shaderc failed to compile " + name + " (" + filename + "): " + result.GetErrorMessage();
        return {};
    }
#ifdef GGML_VULKAN_VALIDATE
    spv_context context = spvContextCreate(spv16 ? SPV_ENV_VULKAN_1_3 : SPV_ENV_VULKAN_1_2);
    spv_diagnostic diagnostic = nullptr;
    if (spvValidateBinary(context, result.cbegin(), result.cend() - result.cbegin(), &diagnostic) != SPV_SUCCESS) {
        error = "SPIR-V validation failed for " + name + ": " + (diagnostic ? diagnostic->error : "no diagnostic");
    }
    spvDiagnosticDestroy(diagnostic);
    spvContextDestroy(context);
    if (!error.empty()) {
        return {};
    }
#endif
    return result;
}

static uint64_t cache_hash(size_t size, const char * data, bool optimize, const char * epilogue, size_t epilogue_size, size_t n_slots) {
    uint64_t h = 1469598103934665603ULL;
    const auto mix = [&](const void * p, size_t n) {
        const auto * b = static_cast<const unsigned char *>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    };
    const uint64_t sources_hash = ggml_vk_embedded_shader_sources_hash();
    const uint32_t magic = 0x56504b31u; // "1KPV" cache format version
    mix(&magic, sizeof(magic));
    mix(&sources_hash, sizeof(sources_hash));
    const unsigned char opt = optimize ? 1 : 0;
    mix(&opt, sizeof(opt));
    mix(&n_slots, sizeof(n_slots));
    mix(data, size);
    mix(epilogue, epilogue_size);
    return h;
}

static std::string cache_dir() {
    // LLAMA_VULKAN_SHADER_CACHE: =0: disable the on-disk SPIR-V cache for runtime-compiled shaders
    const char * disable = getenv("LLAMA_VULKAN_SHADER_CACHE");
    if (disable && strcmp(disable, "0") == 0) {
        return {};
    }
    // LLAMA_VULKAN_SHADER_CACHE_DIR: =<dir>: location of the SPIR-V cache, default $XDG_CACHE_HOME (or ~/.cache)/llama.cpp/vulkan-shaders
    const char * dir = getenv("LLAMA_VULKAN_SHADER_CACHE_DIR");
    if (dir && *dir) {
        return dir;
    }
    const char * xdg = getenv("XDG_CACHE_HOME");
    if (xdg && *xdg) {
        return std::string(xdg) + "/llama.cpp/vulkan-shaders";
    }
    const char * home = getenv("HOME");
    if (home && *home) {
        return std::string(home) + "/.cache/llama.cpp/vulkan-shaders";
    }
    return {};
}

static bool cache_read(uint64_t key, std::vector<uint32_t> & out) {
    const std::string dir = cache_dir();
    if (dir.empty()) {
        return false;
    }
    std::ifstream f(dir + "/" + std::to_string(key) + ".spv", std::ios::binary);
    if (!f) {
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || bytes % 4 != 0) {
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize((size_t) bytes / 4);
    f.read(reinterpret_cast<char *>(out.data()), bytes);
    return f.good() && out.size() >= 5 && out[0] == 0x07230203u;
}

static void cache_write(uint64_t key, const std::vector<uint32_t> & words) {
    const std::string dir = cache_dir();
    if (dir.empty() || words.empty()) {
        return;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        return;
    }
    const std::string path = dir + "/" + std::to_string(key) + ".spv";
    const std::string tmp = path + ".tmp." + std::to_string(
        (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count());
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            return;
        }
        f.write(reinterpret_cast<const char *>(words.data()), (std::streamsize) (words.size() * sizeof(uint32_t)));
        if (!f) {
            f.close();
            std::filesystem::remove(tmp, ec);
            return;
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
    }
}

} // namespace

void ggml_vk_compile_shader_variant(size_t size, const char * data, bool optimize, const char * epilogue, size_t epilogue_size, size_t n_slots,
                                    void (*receive)(void *, const uint32_t *, size_t, const char *), void * user) {
    const uint64_t key = cache_hash(size, data, optimize, epilogue, epilogue_size, n_slots);
    std::vector<uint32_t> cached;
    if (cache_read(key, cached)) {
        receive(user, cached.data(), cached.size(), nullptr);
        return;
    }

    std::string error;
    auto result = compile_variant(size, data, optimize, error, epilogue, epilogue_size, n_slots);
    if (error.empty()) {
        std::vector<uint32_t> words(result.cbegin(), result.cend());
        cache_write(key, words);
        receive(user, words.data(), words.size(), nullptr);
    } else {
        receive(user, nullptr, 0, error.c_str());
    }
}
