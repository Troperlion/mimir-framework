#pragma once
#include "FrameworkLog.hpp"
#include "MemoryGuard.hpp"
#include "SkipConnectionControl.hpp"
#include "LiveModelConfig.hpp"
#include "viz/ReconstructionLossSelection.hpp"
#include "viz/TerminalModelGraph.hpp"
#include "viz/BrandAssets.hpp"
#include "viz/ComponentUsage.hpp"
#include "DebugJsonExportDialog.hpp"

#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <map>
#include <vector>
#include <deque>
#include <mutex>
#include <streambuf>
#include <memory>
#include <cerrno>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <algorithm>
#include <limits>
#include <atomic>
#if defined(_WIN32)
#include <io.h>
#ifndef STDOUT_FILENO
#define STDOUT_FILENO 1
#endif
struct winsize {
    unsigned short ws_row;
    unsigned short ws_col;
    unsigned short ws_xpixel;
    unsigned short ws_ypixel;
};
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

// Petit streambuf qui écrit directement dans un file descriptor (ex: /dev/tty).
// Objectif: permettre à l'UI d'écrire sur le terminal même si stdout/stderr sont redirigés.
class FdStreamBuf final : public std::streambuf {
  public:
    explicit FdStreamBuf(int fd) : fd_(fd) { setp(buffer_, buffer_ + sizeof(buffer_) - 1); }

    FdStreamBuf(const FdStreamBuf &) = delete;
    FdStreamBuf &operator=(const FdStreamBuf &) = delete;

  protected:
    int_type overflow(int_type ch) override {
        if (ch != traits_type::eof()) {
            *pptr() = static_cast<char>(ch);
            pbump(1);
        }
        return flushBuffer() == 0 ? ch : traits_type::eof();
    }

    int sync() override { return flushBuffer() == 0 ? 0 : -1; }

  private:
    int flushBuffer() {
        const std::ptrdiff_t n = pptr() - pbase();
        if (n <= 0) {
            return 0;
        }

        framework_log_write(pbase(), static_cast<size_t>(n));

        const char *data = pbase();
        std::ptrdiff_t remaining = n;
        while (fd_ >= 0 && remaining > 0) {
#if defined(_WIN32)
            const int written = _write(fd_, data, static_cast<unsigned int>(remaining));
#else
            const ssize_t written = ::write(fd_, data, static_cast<size_t>(remaining));
#endif
            if (written < 0) {
                if (errno == EINTR)
                    continue;
                break;
            }
            data += written;
            remaining -= written;
        }

        pbump(-static_cast<int>(n));
        return remaining == 0 ? 0 : -1;
    }

    int fd_;
    char buffer_[8192];
};

// ============================================================================
// Interface Htop-like pour monitoring de l'entraînement
// ============================================================================
class HtopDisplay {
  private:
    struct winsize terminal_size{};
    int width = 80, height = 24;
    bool display_enabled;
    std::chrono::steady_clock::time_point start_time;

    // Sortie UI (idéalement /dev/tty ou un dup de l'ancien stdout).
    int out_fd_ = STDOUT_FILENO;
    std::unique_ptr<FdStreamBuf> out_buf_;
    std::unique_ptr<std::ostream> out_;

    bool alt_screen_enabled_ = false;
    std::atomic<int> viz_action_state_{0};
    std::atomic<bool> help_visible_{false};
    bool metrics_visible_ = false;
    size_t metrics_scroll_ = 0;
    size_t metrics_max_scroll_ = 0;
    int metrics_page_rows_ = 1;
    std::atomic<bool> validation_enabled_{false};
    std::atomic<bool> live_overrides_enabled_{false};
    std::atomic<float> live_lr_{0.0f};
    std::atomic<int> live_lr_warmup_steps_{0};
    std::atomic<float> live_kl_beta_{0.0f};
    std::atomic<int> live_kl_warmup_steps_{0};
    std::atomic<bool> live_kl_enabled_{false};
    std::atomic<int> live_selected_parameter_{0};
    std::atomic<int> live_recon_loss_index_{0};
    std::atomic<bool> safe_stop_pending_{false};

    // Buffer de logs affiché dans l'UI (collecte via redirection stdout/stderr).
    mutable std::mutex log_mutex_;
    std::deque<std::string> log_lines_;
    std::string log_partial_;
    size_t log_max_lines_ = 300;

    std::ostream &out() {
        if (out_)
            return *out_;
        return std::cerr;
    }

    static std::string rtrimNewlines(std::string s) {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
            s.pop_back();
        return s;
    }

    static std::vector<std::string> splitLinesKeepNoNewline(const std::string &s) {
        std::vector<std::string> out;
        std::string cur;
        cur.reserve(s.size());
        for (char c : s) {
            if (c == '\r') {
                // ignorer (beaucoup de progress bars font \r)
                continue;
            }
            if (c == '\n') {
                out.push_back(cur);
                cur.clear();
                continue;
            }
            cur.push_back(c);
        }
        out.push_back(cur);
        return out;
    }

    static std::string clipToWidth(const std::string &s, int maxw) {
        if (maxw <= 0)
            return {};
        // Treat UTF-8 glyphs as terminal cells, and discard captured ANSI control
        // sequences before measuring log/model labels. Never split an escape or
        // a multi-byte glyph at the edge of the terminal.
        std::string plain;
        for (size_t i = 0; i < s.size();) {
            if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
                i += 2;
                while (i < s.size()) {
                    const unsigned char c = static_cast<unsigned char>(s[i++]);
                    if (c >= 0x40 && c <= 0x7e)
                        break;
                }
            } else {
                const unsigned char c = static_cast<unsigned char>(s[i++]);
                if (c >= 32)
                    plain.push_back(static_cast<char>(c));
                else if (c == '\t')
                    plain.push_back(' ');
            }
        }
        size_t glyphs = 0;
        for (unsigned char c : plain)
            if ((c & 0xc0) != 0x80)
                ++glyphs;
        if (glyphs <= size_t(maxw))
            return plain;
        size_t end = 0, kept = 0;
        while (end < plain.size() && kept < size_t(maxw - 1)) {
            ++end;
            while (end < plain.size() && (static_cast<unsigned char>(plain[end]) & 0xc0) == 0x80)
                ++end;
            ++kept;
        }
        return plain.substr(0, end) + "…";
    }

    // Wrap simple (sans tenir compte des codes ANSI) pour éviter les débordements.
    static std::vector<std::string> wrapToWidth(const std::string &s, int maxw) {
        std::vector<std::string> out;
        if (maxw <= 0)
            return out;
        if ((int)s.size() <= maxw) {
            out.push_back(s);
            return out;
        }
        size_t i = 0;
        while (i < s.size()) {
            const size_t n = std::min<size_t>((size_t)maxw, s.size() - i);
            out.push_back(s.substr(i, n));
            i += n;
        }
        return out;
    }

    // CSV export (mêmes colonnes que Visualizer::saveLossHistory)
    struct CsvRecord {
        int step;
        int epoch;
        int total_epochs;
        int batch;
        int total_batches;
        float loss;
        float avg_loss;
        float lr;
        int batch_time_ms;
        float bps;
        size_t memory_mb;
        double allocator_memory_mb;
        size_t params;
        float mse;
        float kl_divergence;
        float kl_beta_effective;
        float wasserstein;
        float entropy_diff;
        float moment_mismatch;
        float spatial_coherence;
        float temporal_consistency;
        float timestep;
        float grad_norm;
        float grad_max;
        int opt_type;
        int opt_step;
        float opt_beta1;
        float opt_beta2;
        float opt_eps;
        float opt_weight_decay;
        // Métriques de validation (renseignées uniquement pour is_val=true)
        float val_loss = 0.f;
        float val_mse = 0.f;
        int val_step = -1;
        bool is_val = false;
    };

    bool csv_enabled = false; // Automatic persistence belongs to AsyncMonitor.
    std::string csv_log_file = "checkpoints/htop_metrics.csv";
    std::vector<CsvRecord> csv_history;

    void saveLossHistoryCsv(const std::string &filepath) const {
        try {
            std::filesystem::path p(filepath);
            if (p.has_parent_path()) {
                std::error_code ec;
                std::filesystem::create_directories(p.parent_path(), ec);
            }
        } catch (...) {
            // Best-effort: si on ne peut pas créer le dossier, on tente quand même d'écrire.
        }

        std::ofstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "Erreur: impossible d'ouvrir " << filepath << " pour écriture"
                      << std::endl;
            return;
        }

        file
            << "step,epoch,total_epochs,batch,total_batches,loss,avg_loss,learning_rate,batch_time_ms,bps,memory_mb,allocator_memory_mb,params,mse,kl_divergence,kl_beta_effective,wasserstein,entropy_diff,moment_mismatch,spatial_coherence,temporal_consistency,timestep,grad_norm,grad_max,opt_type,opt_step,opt_beta1,opt_beta2,opt_eps,opt_weight_decay,val_loss,val_mse,val_step"
            << std::endl;
        file << std::defaultfloat << std::setprecision(std::numeric_limits<float>::max_digits10);

        for (const auto &record : csv_history) {
            file << record.step << "," << record.epoch << "," << record.total_epochs << ","
                 << record.batch << "," << record.total_batches << "," << record.loss << ","
                 << record.avg_loss << "," << record.lr << "," << record.batch_time_ms << ","
                 << record.bps << "," << record.memory_mb << "," << record.allocator_memory_mb
                 << "," << record.params << "," << record.mse << "," << record.kl_divergence << ","
                 << record.kl_beta_effective << "," << record.wasserstein << ","
                 << record.entropy_diff << "," << record.moment_mismatch << ","
                 << record.spatial_coherence << "," << record.temporal_consistency << ","
                 << record.timestep << "," << record.grad_norm << "," << record.grad_max << ","
                 << record.opt_type << "," << record.opt_step << "," << record.opt_beta1 << ","
                 << record.opt_beta2 << "," << record.opt_eps << "," << record.opt_weight_decay
                 << ",";
            if (record.is_val)
                file << record.val_loss;
            file << ",";
            if (record.is_val)
                file << record.val_mse;
            file << "," << (record.is_val ? std::to_string(record.val_step) : "") << std::endl;
        }
    }

    // Statistiques
    struct Stats {
        int current_epoch;
        int total_epochs;
        int current_batch;
        int total_batches;
        float current_loss;
        float avg_loss;
        float kl_divergence;
        float wasserstein;
        float entropy_diff;
        float moment_mismatch;
        float spatial_coherence;
        float temporal_consistency;
        float mse_loss;
        float kl_beta_effective;
        float grad_norm;
        float grad_max;
        float learning_rate;
        int opt_type;
        int opt_step;
        float opt_beta1;
        float opt_beta2;
        float opt_eps;
        float opt_weight_decay;
        int batch_time_ms;
        size_t memory_used_mb;
        double allocator_memory_mb;
        size_t memory_freed_mb;
        float batches_per_sec;
        int eta_seconds;
        size_t total_params;
        float timestep;

        // Type de loss recon utilisée par le modèle (ex: "MSE", "L1").
        std::string recon_loss_type;
        std::map<std::string, double> model_metrics;
    } stats;

  public:
    enum class VizActionState { Ready = 0, Opening = 1, Active = 2, Unavailable = 3 };

    explicit HtopDisplay(int out_fd = STDOUT_FILENO) : display_enabled(true), out_fd_(out_fd) {
        out_buf_ = std::make_unique<FdStreamBuf>(out_fd_);
        out_ = std::make_unique<std::ostream>(out_buf_.get());
        getTerminalSize();
        start_time = std::chrono::steady_clock::now();
        stats = {};
    }

    ~HtopDisplay() {
        leaveAltScreen();
        showCursor();
    }

    void getTerminalSize() {
#if defined(_WIN32)
        width = 120;
        height = 40;
#else
        if (ioctl(out_fd_, TIOCGWINSZ, &terminal_size) == 0 && terminal_size.ws_col > 0 &&
            terminal_size.ws_row > 0) {
            width = terminal_size.ws_col;
            height = terminal_size.ws_row;
        }
#endif
    }

    void enterAltScreen() {
        if (alt_screen_enabled_)
            return;
        // 1049h: alternate screen + save cursor state.
        out() << "\033[?1049h\033[H" << std::flush;
        alt_screen_enabled_ = true;
    }

    void leaveAltScreen() {
        if (!alt_screen_enabled_)
            return;
        out() << "\033[?1049l" << std::flush;
        alt_screen_enabled_ = false;
    }

    void clearScreen() { out() << "\033[2J\033[H" << std::flush; }

    void resetCursor() {
        // Retourner au début sans effacer (plus rapide)
        out() << "\033[H" << std::flush;
    }

    void hideCursor() { out() << "\033[?25l" << std::flush; }

    void showCursor() { out() << "\033[?25h" << std::flush; }

    void setVizActionState(VizActionState state) {
        viz_action_state_.store(static_cast<int>(state), std::memory_order_relaxed);
    }

    void setRuntimeConfiguration(std::shared_ptr<LiveModelConfig> config) {
        std::atomic_store(&runtime_config_, std::move(config));
    }
    std::shared_ptr<LiveModelConfig> runtime_config_ = std::make_shared<LiveModelConfig>();
    RuntimeConfigEditor config_editor_;
    DebugJsonExportDialog debug_json_dialog_;
    Mimir::Viz::TerminalModelGraphView model_graph_view_;
    bool modelGraphVisible() const { return model_graph_view_.visible; }
    void modelGraphKey(char key) {
        auto config = std::atomic_load(&runtime_config_);
        auto &view = model_graph_view_;
        if (!view.visible) {
            view.visible = true;
            view.follow = true;
        } else if (key == 'g' || key == 'G' || key == '\033')
            view.visible = false;
        else if (key == 'r' || key == 'R') {
            view.selected = 0;
            view.pan_x = view.pan_y = 0;
            view.follow = true;
        } else if (key == '\t')
            modelGraphMove('B');
        config->requestModelGraph(view.visible);
    }
    void modelGraphMove(char arrow) {
        auto graph = std::atomic_load(&runtime_config_)->modelGraph();
        const size_t count = graph ? graph->at("nodes").size() : 0;
        auto &view = model_graph_view_;
        if (arrow == 'A')
            view.move(-1, count);
        else if (arrow == 'B')
            view.move(1, count);
        else if (arrow == '5' || arrow == '6')
            view.move((arrow == '5' ? -1 : 1) * std::max(1, (height - 13) / 4), count);
        else {
            view.pan_x += arrow == 'D' ? -8 : 8;
            view.follow = false;
        }
    }
    void renderModelGraph() {
        const auto config = std::atomic_load(&runtime_config_);
        config->requestModelGraph(true);
        if (width < 32 || height < 14) {
            resetCursor();
            clearLine();
            out() << clipToWidth("Graphe: agrandir le terminal (G fermer)", std::max(1, width))
                  << std::flush;
            return;
        }
        const auto snapshot = config->modelGraph();
        const auto lines = model_graph_view_.lines(snapshot.get(), width, height);
        for (int row = 1; row <= height; ++row) {
            moveCursor(row, 1);
            clearLine();
            if (row <= static_cast<int>(lines.size()))
                out() << "| " << clipToWidth(lines[row - 1], std::max(1, width - 4)) << " |";
        }
        out() << std::flush;
    }
    bool debugJsonVisible() const { return debug_json_dialog_.visible; }
    void debugJsonKey(char key) {
        auto &form = debug_json_dialog_;
        if (!form.visible) {
            form.open(std::atomic_load(&runtime_config_)->debugJsonDirectory());
            return;
        }
        if (key == '\033')
            form.visible = false;
        else if (key == '\t')
            form.move();
        else if (key == '\r' || key == '\n')
            form.submit(*std::atomic_load(&runtime_config_));
        else if (static_cast<unsigned char>(key) >= 128) {
            auto &value = form.selected == 0 ? form.directory : form.filename;
            if (form.replace)
                value.clear();
            form.replace = false;
            if (value.size() < 4096)
                value += key;
        } else
            form.text(static_cast<unsigned char>(key));
    }
    void renderDebugJsonDialog() {
        const int columns = std::max(1, width - 4);
        auto line = [&](int row, const std::string &value) {
            moveCursor(row, 1);
            clearLine();
            const auto text = clipToWidth(value, columns);
            out() << "| " << text
                  << std::string(std::max(0, columns - static_cast<int>(text.size())), ' ') << " |";
        };
        auto &form = debug_json_dialog_;
        line(1, std::string(columns, '='));
        line(2, "EXPORT DEBUGJSON");
        line(3, "Tab: champ suivant  Entree: exporter  Esc: annuler");
        line(4, "L'entrainement continue pendant la saisie.");
        line(5, std::string(form.selected == 0 ? "> Dossier : " : "  Dossier : ") + form.directory +
                    (form.selected == 0 ? "_" : ""));
        line(6, std::string(form.selected == 1 ? "> Fichier : " : "  Fichier : ") + form.filename +
                    (form.selected == 1 ? "_" : ""));
        line(7, form.message);
        line(8, "La saisie remplace le champ selectionne. Choisir un nouveau fichier.");
        line(9, std::string(columns, '='));
        for (int row = 10; row <= height; ++row) {
            moveCursor(row, 1);
            clearLine();
        }
        out() << std::flush;
    }
    void setSkipConnectionControl(std::shared_ptr<SkipConnectionControl> control) {
        std::atomic_store(&skip_control_, std::move(control));
    }
    std::shared_ptr<SkipConnectionControl> skip_control_ =
        std::make_shared<SkipConnectionControl>();
    void setHelpVisible(bool visible) { help_visible_.store(visible, std::memory_order_relaxed); }

    void setLiveControlState(bool validation_enabled, bool overrides_enabled, float learning_rate,
                             int lr_warmup_steps, float kl_beta, int kl_warmup_steps,
                             bool kl_enabled, int selected_parameter, int recon_loss_index) {
        validation_enabled_.store(validation_enabled, std::memory_order_relaxed);
        live_overrides_enabled_.store(overrides_enabled, std::memory_order_relaxed);
        live_lr_.store(learning_rate, std::memory_order_relaxed);
        live_lr_warmup_steps_.store(lr_warmup_steps, std::memory_order_relaxed);
        live_kl_beta_.store(kl_beta, std::memory_order_relaxed);
        live_kl_warmup_steps_.store(kl_warmup_steps, std::memory_order_relaxed);
        live_kl_enabled_.store(kl_enabled, std::memory_order_relaxed);
        live_selected_parameter_.store(selected_parameter, std::memory_order_relaxed);
        live_recon_loss_index_.store(recon_loss_index, std::memory_order_relaxed);
    }

    void setSafeStopPending(bool pending) {
        safe_stop_pending_.store(pending, std::memory_order_relaxed);
    }

    void moveCursor(int row, int col) { out() << "\033[" << row << ";" << col << "H"; }

    void clearLine() { out() << "\033[2K"; }

    std::string colorText(const std::string &text, int color) {
        return "\033[" + std::to_string(color) + "m" + text + "\033[0m";
    }

    std::string progressBar(float percent, int bar_width = 40, bool show_percent = true) {
        percent = std::clamp(percent, 0.0f, 100.0f);
        int filled = static_cast<int>(percent / 100.0f * bar_width);
        std::stringstream ss;
        ss << "[";
        for (int i = 0; i < bar_width; ++i) {
            if (i < filled) {
                if (percent > 80.0f)
                    ss << colorText("█", 32); // Vert
                else if (percent > 50.0f)
                    ss << colorText("█", 33); // Jaune
                else
                    ss << "█";
            } else if (i == filled)
                ss << "▓";
            else
                ss << "░";
        }
        ss << "]";
        if (show_percent) {
            ss << " " << std::fixed << std::setprecision(1) << percent << "%";
        }
        return ss.str();
    }

    std::string memoryBar(size_t used_mb, size_t total_mb, int bar_width = 30) {
        float percent = (float)used_mb / total_mb * 100.0f;
        int filled = static_cast<int>(std::min(percent, 100.0f) / 100.0f * bar_width);
        std::stringstream ss;
        ss << "[";
        for (int i = 0; i < bar_width; ++i) {
            if (i < filled) {
                if (percent > 100.0f)
                    ss << colorText("█", 91); // Rouge clignotant
                else if (percent > 80.0f)
                    ss << colorText("█", 31); // Rouge
                else if (percent > 60.0f)
                    ss << colorText("█", 33); // Jaune
                else
                    ss << colorText("█", 32); // Vert
            } else {
                ss << "░";
            }
        }
        ss << "] " << used_mb << "/" << total_mb << " MB";
        if (percent > 100.0f) {
            ss << colorText(" ⚠ OVERFILL!", 91);
        }
        return ss.str();
    }

    std::string metricBar(const std::string &label, float value, float scale = 1.0f,
                          int bar_width = 25) {
        float percent = std::min(value * scale * 100.0f, 100.0f);
        int filled = static_cast<int>(percent / 100.0f * bar_width);
        std::stringstream ss;
        ss << std::left << std::setw(18) << label << " [";
        for (int i = 0; i < bar_width; ++i) {
            if (i < filled) {
                if (percent > 75.0f)
                    ss << colorText("█", 31); // Rouge = élevé
                else if (percent > 50.0f)
                    ss << colorText("█", 33); // Jaune
                else if (percent > 25.0f)
                    ss << colorText("█", 32); // Vert
                else
                    ss << "▓";
            } else {
                ss << "░";
            }
        }
        ss << "] " << std::fixed << std::setprecision(6) << value;
        return ss.str();
    }

    std::string formatTime(int seconds) {
        int hours = seconds / 3600;
        int mins = (seconds % 3600) / 60;
        int secs = seconds % 60;
        std::stringstream ss;
        if (hours > 0)
            ss << hours << "h ";
        ss << std::setw(2) << std::setfill('0') << mins << ":" << std::setw(2) << std::setfill('0')
           << secs;
        return ss.str();
    }

    void updateStats(int epoch, int total_epochs, int batch, int total_batches, float loss,
                     float avg_loss, float lr, int batch_time_ms, size_t memory_mb,
                     double allocator_memory_mb, size_t memory_freed, float bps, size_t params,
                     float t, float kl, float kl_beta_effective, float wass, float ent, float mom,
                     float spat, float temp, float mse, const std::string &recon_loss_type,
                     float grad_norm, float grad_max, int opt_type, int opt_step, float opt_beta1,
                     float opt_beta2, float opt_eps, float opt_weight_decay,
                     const std::map<std::string, double> &model_metrics = {}) {
        // Guard: éviter divisions par zéro dans l'UI (0/0 => NaN).
        const int safe_total_epochs = std::max(1, total_epochs);
        const int safe_total_batches = std::max(1, total_batches);
        const int safe_epoch = std::clamp(epoch, 0, safe_total_epochs);
        const int safe_batch = std::clamp(batch, 0, safe_total_batches);

        stats.current_epoch = safe_epoch;
        stats.total_epochs = safe_total_epochs;
        stats.current_batch = safe_batch;
        stats.total_batches = safe_total_batches;
        stats.current_loss = loss;
        stats.avg_loss = avg_loss;
        stats.learning_rate = lr;
        stats.batch_time_ms = batch_time_ms;
        stats.memory_used_mb = memory_mb;
        stats.allocator_memory_mb = allocator_memory_mb;
        stats.memory_freed_mb = memory_freed;
        stats.batches_per_sec = bps;
        stats.total_params = params;
        stats.timestep = t;
        stats.kl_divergence = kl;
        stats.wasserstein = wass;
        stats.entropy_diff = ent;
        stats.moment_mismatch = mom;
        stats.spatial_coherence = spat;
        stats.temporal_consistency = temp;
        stats.mse_loss = mse;
        stats.kl_beta_effective = kl_beta_effective;
        stats.recon_loss_type = recon_loss_type;
        stats.grad_norm = grad_norm;
        stats.grad_max = grad_max;
        stats.opt_type = opt_type;
        stats.opt_step = opt_step;
        stats.opt_beta1 = opt_beta1;
        stats.opt_beta2 = opt_beta2;
        stats.opt_eps = opt_eps;
        stats.opt_weight_decay = opt_weight_decay;
        stats.model_metrics = model_metrics;

        // Calculer ETA (best-effort mais stable):
        // - préfère bps fourni
        // - sinon utilise batch_time_ms si dispo
        // - sinon moyenne depuis le début (progress/elapsed)
        const int batches_remaining = (safe_total_epochs - safe_epoch) * safe_total_batches +
                                      (safe_total_batches - safe_batch);
        float effective_bps = bps;
        if (effective_bps <= 0.0f && batch_time_ms > 0) {
            effective_bps = 1000.0f / static_cast<float>(std::max(1, batch_time_ms));
        }
        if (effective_bps <= 0.0f) {
            const auto now = std::chrono::steady_clock::now();
            const float elapsed_s = std::max(
                0.001f,
                (float)std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time)
                        .count() /
                    1000.0f);
            const int processed = std::max(0, (safe_epoch - 1) * safe_total_batches + safe_batch);
            if (processed > 0) {
                effective_bps = (float)processed / elapsed_s;
            }
        }

        stats.batches_per_sec = effective_bps;
        if (effective_bps > 0.0f) {
            stats.eta_seconds =
                static_cast<int>(std::max(0.0f, (float)batches_remaining / effective_bps));
        } else {
            stats.eta_seconds = 0;
        }

        if (csv_enabled) {
            CsvRecord record;
            record.step = static_cast<int>(csv_history.size());
            record.epoch = safe_epoch;
            record.total_epochs = safe_total_epochs;
            record.batch = safe_batch;
            record.total_batches = safe_total_batches;
            record.loss = loss;
            record.avg_loss = avg_loss;
            record.lr = lr;
            record.batch_time_ms = batch_time_ms;
            record.bps = bps;
            record.memory_mb = memory_mb;
            record.allocator_memory_mb = allocator_memory_mb;
            record.params = params;
            record.mse = mse;
            record.kl_divergence = kl;
            record.kl_beta_effective = kl_beta_effective;
            record.wasserstein = wass;
            record.entropy_diff = ent;
            record.moment_mismatch = mom;
            record.spatial_coherence = spat;
            record.temporal_consistency = temp;
            record.timestep = t;
            record.grad_norm = grad_norm;
            record.grad_max = grad_max;
            record.opt_type = opt_type;
            record.opt_step = opt_step;
            record.opt_beta1 = opt_beta1;
            record.opt_beta2 = opt_beta2;
            record.opt_eps = opt_eps;
            record.opt_weight_decay = opt_weight_decay;
            csv_history.push_back(record);

            saveLossHistoryCsv(csv_log_file);
        }
    }

    void setCsvEnabled(bool enabled) { csv_enabled = enabled; }

    // Enregistre une ligne de validation dans le CSV (thread-safe : appelé depuis le thread d'entraînement).
    void addValidationRecord(float val_loss_v, float val_mse_v, int val_step_v) {
        if (!csv_enabled)
            return;
        CsvRecord r{};
        r.step = static_cast<int>(csv_history.size());
        r.val_loss = val_loss_v;
        r.val_mse = val_mse_v;
        r.val_step = val_step_v;
        r.is_val = true;
        csv_history.push_back(r);
        saveLossHistoryCsv(csv_log_file);
    }

    void setCsvLogFile(const std::string &filepath) {
        csv_log_file = filepath;
        std::cerr << "[htop] csv_log_file=" << csv_log_file << std::endl;
    }

    void configKey(char key) {
        auto config = std::atomic_load(&runtime_config_);
        auto &editor = config_editor_;
        if (!editor.editing && (key == 'c' || key == 'C'))
            editor.toggle();
        else if (key == '\033')
            editor.cancel();
        else if (key == '\r' || key == '\n')
            editor.enter(*config);
        else if (key == '\t')
            editor.move(1, config->snapshot().size());
        else
            editor.text(static_cast<unsigned char>(key));
    }
    void configMove(int delta) {
        config_editor_.move(delta, std::atomic_load(&runtime_config_)->snapshot().size());
    }
    bool configVisible() const { return config_editor_.visible; }

    bool metricsVisible() const { return metrics_visible_; }
    size_t metricsScrollOffset() const { return metrics_scroll_; }
    void metricsKey(char key) {
        if (key == '\033')
            metrics_visible_ = false;
        else if (key == 'm' || key == 'M')
            metrics_visible_ = !metrics_visible_;
    }
    void metricsMove(int lines) {
        metrics_scroll_ = static_cast<size_t>(
            std::clamp<long long>(static_cast<long long>(metrics_scroll_) + lines, 0,
                                  static_cast<long long>(metrics_max_scroll_)));
    }
    void metricsArrow(char key) {
        if (key == 'A')
            metricsMove(-1);
        else if (key == 'B')
            metricsMove(1);
        else if (key == '5' || key == 'D')
            metricsMove(-metrics_page_rows_);
        else if (key == '6' || key == 'C')
            metricsMove(metrics_page_rows_);
        else if (key == 'H' || key == '1' || key == '7')
            metricsMove(std::numeric_limits<int>::min());
        else if (key == 'F' || key == '4' || key == '8')
            metricsMove(std::numeric_limits<int>::max());
    }

    struct TerminalMetric {
        std::string name;
        double value;
        double reference = 0.;
    };
    std::vector<TerminalMetric> allMetrics() const {
        std::vector<TerminalMetric> result{
            {"Loss", stats.current_loss, 1},
            {"Average loss", stats.avg_loss, 1},
            {"MSE", stats.mse_loss, 1},
            {"KL divergence", stats.kl_divergence, 10},
            {"KL beta effective", stats.kl_beta_effective, 1},
            {"Wasserstein", stats.wasserstein, 1},
            {"Entropy delta", stats.entropy_diff, 10},
            {"Moment mismatch", stats.moment_mismatch, 5},
            {"Spatial coherence", stats.spatial_coherence, 1},
            {"Temporal consistency", stats.temporal_consistency, 1},
            {"Gradient L2", stats.grad_norm, 1000},
            {"Gradient max abs", stats.grad_max, 100},
            {"Learning rate applied", stats.learning_rate},
            {"Optimizer type", double(stats.opt_type)},
            {"Optimizer step", double(stats.opt_step)},
            {"Optimizer beta1", stats.opt_beta1},
            {"Optimizer beta2", stats.opt_beta2},
            {"Optimizer epsilon", stats.opt_eps},
            {"Optimizer weight decay", stats.opt_weight_decay},
            {"Batch time ms", double(stats.batch_time_ms)},
            {"Batches per second", stats.batches_per_sec},
            {"RAM MiB", double(stats.memory_used_mb),
             MemoryGuard::instance().getLimit() / (1024. * 1024.)},
            {"Allocator MiB", stats.allocator_memory_mb},
            {"RAM guard limit MiB", MemoryGuard::instance().getLimit() / (1024. * 1024.)},
            {"Freed RAM MiB", double(stats.memory_freed_mb)},
            {"Parameters", double(stats.total_params)},
            {"Epoch", double(stats.current_epoch), double(stats.total_epochs)},
            {"Total epochs", double(stats.total_epochs)},
            {"Batch", double(stats.current_batch), double(stats.total_batches)},
            {"Total batches", double(stats.total_batches)},
            {"Timestep", stats.timestep}};
        if (const auto config = std::atomic_load(&runtime_config_)) {
            const auto diagnostic = config->gradient_diagnostics.snapshot();
            if (diagnostic.samples) {
                result.push_back({"Gradient clipping rate percent", diagnostic.clip_rate, 100});
                result.push_back({"Gradient norm median", diagnostic.grad_norm_median});
                result.push_back({"Gradient norm p95", diagnostic.grad_norm_p95});
                result.push_back(
                    {"Gradient norm unclipped max", diagnostic.grad_norm_unclipped_max});
                result.push_back({"Gradient nonfinite samples", double(diagnostic.nonfinite)});
                result.push_back({"Gradient diagnostic samples", double(diagnostic.samples)});
            }
        }
        result.push_back({"Learning rate configured", live_lr_.load()});
        result.push_back({"LR warmup steps", double(live_lr_warmup_steps_.load())});
        result.push_back({"KL beta configured", live_kl_beta_.load()});
        result.push_back({"KL warmup steps", double(live_kl_warmup_steps_.load())});
        const auto components = MimirViz::componentUsages(stats.model_metrics);
        double total_time = 0., total_memory = 0.;
        for (const auto &component : components) {
            total_time += component.second.timeMs();
            total_memory += component.second.memoryBytes();
        }
        for (const auto &metric : stats.model_metrics) {
            double reference = 0.;
            if (metric.first.rfind("component_usage", 0) == 0) {
                if (metric.first.find("_ms") != std::string::npos)
                    reference = total_time;
                else if (metric.first.find("_bytes") != std::string::npos)
                    reference = total_memory;
            }
            result.push_back({metric.first, metric.second, reference});
        }
        return result;
    }

    void renderAllMetrics() {
        resetCursor();
        hideCursor();
        if (width < 20 || height < 7) {
            moveCursor(1, 1);
            clearLine();
            out() << clipToWidth("Metrics: agrandir (M fermer)", std::max(1, width - 1))
                  << std::flush;
            return;
        }
        const int columns = std::max(1, width - 4);
        metrics_page_rows_ = std::max(1, height - 4);
        std::vector<std::string> lines;
        const auto values = allMetrics();
        if (!stats.recon_loss_type.empty())
            lines.push_back("Reconstruction loss = " + stats.recon_loss_type);
        for (const auto &metric : values) {
            std::ostringstream stream;
            stream << metric.name << " = " << std::setprecision(9) << std::defaultfloat
                   << metric.value;
            std::string text = stream.str();
            std::string segment;
            int cells = 0;
            // Wrap complete UTF-8 glyphs so the entire key and value remain
            // reachable, including long per-layer names in a narrow terminal.
            for (size_t i = 0; i < text.size();) {
                if (cells == columns) {
                    lines.push_back(segment);
                    segment.clear();
                    cells = 0;
                }
                const unsigned char c = static_cast<unsigned char>(text[i]);
                if (c < 32 || c == 127) {
                    segment += '?';
                    ++i;
                } else {
                    const size_t start = i++;
                    while (i < text.size() && (static_cast<unsigned char>(text[i]) & 0xc0) == 0x80)
                        ++i;
                    segment.append(text, start, i - start);
                }
                ++cells;
            }
            lines.push_back(std::move(segment));
            if (metric.reference > 0. && std::isfinite(metric.value))
                lines.push_back(progressBar(float(std::abs(metric.value) * 100. / metric.reference),
                                            std::max(1, std::min(40, columns - 2)), false));
        }
        metrics_max_scroll_ =
            lines.size() > size_t(metrics_page_rows_) ? lines.size() - metrics_page_rows_ : 0;
        metrics_scroll_ = std::min(metrics_scroll_, metrics_max_scroll_);
        auto line = [&](int row, const std::string &value, bool styled = false) {
            if (row < 1 || row > height)
                return;
            moveCursor(row, 2);
            clearLine();
            out() << (styled ? value : clipToWidth(value, std::max(0, width - 3)));
        };
        line(1, "TOUTES LES METRIQUES  [M / Esc] fermer");
        line(2, "Haut/Bas: defiler | PgUp/PgDn | Home/End | barres: amplitude");
        for (int i = 0; i < metrics_page_rows_; ++i) {
            const size_t index = metrics_scroll_ + size_t(i);
            line(3 + i, index < lines.size() ? lines[index] : std::string(), true);
        }
        if (height >= 2)
            line(height - 1,
                 std::to_string(values.size() + (stats.recon_loss_type.empty() ? 0 : 1)) +
                     " metriques | lignes " + std::to_string(metrics_scroll_ + 1) + "-" +
                     std::to_string(std::min(lines.size(), metrics_scroll_ + metrics_page_rows_)) +
                     "/" + std::to_string(lines.size()));
        line(height, "[M/Esc] Retour | Metriques completes, valeurs signees conservees");
        out() << std::flush;
    }

    void renderConfiguration() {
        if (width < 32 || height < 10) {
            resetCursor();
            clearLine();
            out() << clipToWidth("Config: agrandir le terminal (C fermer)", std::max(1, width))
                  << std::flush;
            return;
        }
        const auto rows = std::atomic_load(&runtime_config_)->snapshot();
        auto &editor = config_editor_;
        if (!rows.empty())
            editor.selected = std::min(editor.selected, rows.size() - 1);
        if (editor.editing)
            for (size_t i = 0; i < rows.size(); ++i)
                if (rows[i].key == editor.editing_key)
                    editor.selected = i;
        const int columns = std::max(1, width - 4);
        const size_t count = static_cast<size_t>(std::max(1, height - 9));
        const size_t first = (editor.selected / count) * count;
        auto line = [&](int row, const std::string &text) {
            moveCursor(row, 1);
            clearLine();
            const std::string shown = clipToWidth(text, columns);
            out() << "| " << shown
                  << std::string(std::max(0, columns - static_cast<int>(shown.size())), ' ')
                  << " |";
        };
        line(1, std::string(columns, '='));
        line(2, "CONFIGURATION DU MODELE  [C] fermer  [Esc] annuler");
        line(3, "Fleches: choisir / pages  Entree: modifier puis valider");
        line(4, "DIRECT = modifiable  FIXE = reconstruction / redemarrage requis");
        int row = 5;
        for (size_t i = first; i < rows.size() && i < first + count; ++i) {
            const auto &e = rows[i];
            const bool selected = i == editor.selected;
            std::string value = LiveModelConfig::display(e.value);
            if (e.pending)
                value += " -> " + LiveModelConfig::display(*e.pending) + " (en attente)";
            const auto text =
                std::string(selected ? "> " : "  ") +
                (e.owner == LiveModelConfig::Owner::ReadOnly ? "FIXE   " : "DIRECT ") + e.key +
                " = " + value;
            line(row++, text);
        }
        while (row < height - 3)
            line(row++, "");
        if (height >= 8) {
            const std::string selected_note =
                rows.empty() ? "Aucun modele attache" : rows[editor.selected].note;
            line(height - 3, editor.message.empty() ? selected_note : editor.message);
            line(height - 2,
                 editor.editing
                     ? editor.editing_key + " > " + editor.buffer + "_"
                     : "Entree pour modifier. Valeurs appliquees par le thread d'entrainement.");
            line(height - 1, std::to_string(rows.empty() ? 0 : editor.selected + 1) + "/" +
                                 std::to_string(rows.size()));
            line(height, std::string(columns, '='));
        }
        out() << std::flush;
    }

    void render() {
        if (!display_enabled)
            return;
        getTerminalSize();
        if (debug_json_dialog_.visible) {
            renderDebugJsonDialog();
            return;
        }
        if (config_editor_.visible) {
            renderConfiguration();
            return;
        }
        if (modelGraphVisible()) {
            renderModelGraph();
            return;
        }
        if (metricsVisible()) {
            renderAllMetrics();
            return;
        }
        resetCursor();
        hideCursor();
        const int footer_row = std::max(1, height);
        int row = 1;
        auto emit = [&](const std::string &text, int color = 0, int column = 2) {
            if (row >= footer_row)
                return false;
            moveCursor(row++, column);
            clearLine();
            const auto clipped = clipToWidth(text, std::max(0, width - column));
            out() << (color ? colorText(clipped, color) : clipped);
            return true;
        };
        if (width < 30 || height < 12) {
            emit("Mímir Framework", 96);
            emit("Loss=" + std::to_string(stats.current_loss));
            emit("Batch=" + std::to_string(stats.current_batch) + "/" +
                 std::to_string(stats.total_batches));
            moveCursor(footer_row, 1);
            clearLine();
            out() << clipToWidth("Agrandir | Ctrl+C: stop", std::max(0, width - 1)) << std::flush;
            return;
        }

        // The SVG occupies six existing compact header rows. All text starts
        // after the icon, so increasing its resolution cannot obscure metrics.
        const auto &icon_rows = Mimir::Viz::mimirTerminalIconRows();
        const bool show_brand_icon = width >= 60;
        const int content_col = show_brand_icon ? 16 : 2;
        const int content_width = std::max(1, width - content_col);
        emit("=  Mímir Framework  =", 96, content_col);
        const auto now = std::chrono::steady_clock::now();
        const int elapsed =
            std::chrono::duration_cast<std::chrono::seconds>(now - start_time).count();
        const int remaining =
            std::max(0, (stats.total_epochs - stats.current_epoch) * stats.total_batches +
                            stats.total_batches - stats.current_batch);
        emit("Uptime: " + formatTime(elapsed) + " | ETA: " +
                 ((remaining > 0 && stats.batches_per_sec <= 0.f)
                      ? std::string("--:--")
                      : formatTime(std::max(0, stats.eta_seconds))),
             36, content_col);
        {
            const int selected =
                std::clamp(live_selected_parameter_.load(std::memory_order_relaxed), 0, 6);
            const char *labels[] = {"LR", "LR-WU", "KL-BETA", "KL-WU", "RECON", "MU x", "LOGVAR x"};
            std::string selected_label = labels[selected];
            if (selected >= 5) {
                const char *key = selected == 5 ? "kl_mu_weight" : "kl_logvar_weight";
                for (const auto &entry : std::atomic_load(&runtime_config_)->snapshot())
                    if (entry.key == key)
                        selected_label +=
                            "=" + LiveModelConfig::display(entry.pending.value_or(entry.value)) +
                            (entry.pending ? " (en attente)" : "");
            }
            const auto skips = std::atomic_load(&skip_control_);
            std::ostringstream controls;
            controls << "[S] SKIPS "
                     << (!skips->available.load() ? "N/A" : (skips->enabled.load() ? "ON" : "OFF"))
                     << " | LIVE " << (live_overrides_enabled_.load() ? "ON" : "NATIVE")
                     << " | VAL " << (validation_enabled_.load() ? "ON" : "OFF") << " | "
                     << selected_label << " | lr=" << std::setprecision(3) << std::scientific
                     << live_lr_.load() << " wu=" << live_lr_warmup_steps_.load()
                     << " kl=" << std::defaultfloat << live_kl_beta_.load()
                     << (live_kl_enabled_.load() ? "" : "(off)")
                     << " kl-wu=" << live_kl_warmup_steps_.load() << " recon="
                     << mimir::viz::reconstructionLossName(live_recon_loss_index_.load());
            emit(controls.str(), 0, content_col);
        }
        const auto progress = [&](const char *name, int current, int total) {
            const float percent = 100.f * current / std::max(1, total);
            const std::string label = std::string(name) + " " + std::to_string(current) + "/" +
                                      std::to_string(total) + " ";
            const int bar_width = content_width - static_cast<int>(label.size()) - 9;
            moveCursor(row++, content_col);
            clearLine();
            out() << colorText(label, 33);
            if (bar_width >= 4)
                out() << progressBar(percent, bar_width);
            else
                out() << clipToWidth(std::to_string(percent).substr(0, 4) + "%",
                                     std::max(0, content_width - static_cast<int>(label.size())));
        };
        progress("EPOCH", stats.current_epoch, stats.total_epochs);
        progress("BATCH", stats.current_batch, stats.total_batches);
        emit(std::string(size_t(content_width), '_'), 0, content_col);
        if (show_brand_icon) {
            for (size_t i = 0; i < icon_rows.size() && i < 6; ++i) {
                moveCursor(1 + static_cast<int>(i), 2);
                out() << icon_rows[i];
            }
        }
        if (help_visible_.load(std::memory_order_relaxed)) {
            for (const char *line :
                 {"HTOP CONTROLS", "H: close help", "C: model configuration (Enter applies)",
                  "G: model graph and detailed planner", "V: open Viz", "D: DebugJSON export",
                  "M: all metrics and bars (arrows, PgUp/PgDn, Home/End)", "N: validation on/off",
                  "S: encoder-decoder skips", "Tab / Up / Down: select live parameter",
                  "Left / Right or - / +: change value", "K: KL on/off", "R: native parameters",
                  "Ctrl+C: safe stop and checkpoint"})
                emit(line);
            for (int i = row; i <= height; ++i) {
                moveCursor(i, 1);
                clearLine();
            }
            out() << std::flush;
            return;
        }
        emit("LOSS METRICS", 95);
        {
            std::ostringstream loss;
            loss << "Current: " << std::setprecision(7) << stats.current_loss
                 << "  Avg: " << stats.avg_loss;
            emit(loss.str(), 93, 4);
        }

        // Native loss diagnostics are independent of model-specific telemetry.
        // Always show them, even when the custom map contains thousands of
        // component entries. Bars represent magnitude; signed values stay exact.
        const std::vector<TerminalMetric> core_metrics{
            {"MSE", stats.mse_loss, 1},
            {"KL", stats.kl_divergence, 10},
            {"KL beta", stats.kl_beta_effective,
             std::max(1e-12f, live_kl_beta_.load()) > 1e-12f ? double(live_kl_beta_.load()) : 1.},
            {"Wass.", stats.wasserstein, 1},
            {"Entropy", stats.entropy_diff, 10},
            {"Moments", stats.moment_mismatch, 5},
            {"Spatial", stats.spatial_coherence, 1},
            {"Temporal", stats.temporal_consistency, 1}};
        const int metric_columns = width >= 76 ? 2 : 1;
        const int metric_cell = std::max(1, (width - 8) / metric_columns);
        for (size_t first = 0; first < core_metrics.size() && row < footer_row;
             first += metric_columns) {
            moveCursor(row, 1);
            clearLine();
            for (int column = 0; column < metric_columns && first + column < core_metrics.size();
                 ++column) {
                const auto &metric = core_metrics[first + column];
                std::ostringstream value;
                value << std::setprecision(4) << std::defaultfloat << metric.value;
                const int bar_width = std::max(1, std::min(22, metric_cell - 22));
                moveCursor(row, 4 + column * metric_cell);
                out() << std::left << std::setw(9) << metric.name;
                const float amplitude =
                    std::isfinite(metric.value)
                        ? float(std::abs(metric.value) * 100. / metric.reference)
                        : 0.f;
                out() << progressBar(amplitude, bar_width, false) << ' '
                      << clipToWidth(value.str(), std::max(1, metric_cell - 12 - bar_width));
            }
            ++row;
        }

        // Root component totals are authoritative. Per-layer machine telemetry
        // remains available in Viz/the graph rather than flooding this overview.
        auto components = MimirViz::componentUsages(stats.model_metrics);
        std::vector<std::pair<std::string, MimirViz::ComponentUsage>> ordered_components(
            components.begin(), components.end());
        std::stable_sort(
            ordered_components.begin(), ordered_components.end(),
            [](const auto &a, const auto &b) { return a.second.timeMs() > b.second.timeMs(); });
        std::vector<std::pair<std::string, double>> signals;
        const auto telemetry = [](const std::string &name) {
            return name.rfind("component_usage/", 0) == 0 ||
                   name.rfind("component_usage_detail/", 0) == 0;
        };
        const std::vector<std::string> priority{"epsilon_ratio",
                                                "epsilon_mse_ratio",
                                                "epsilon_cosine",
                                                "epsilon_rms",
                                                "epsilon_zero_mse",
                                                "last_validation_epsilon_ratio",
                                                "last_validation_epsilon_mse_unweighted"};
        for (const auto &name : priority) {
            const auto found = stats.model_metrics.find(name);
            if (found != stats.model_metrics.end())
                signals.push_back(*found);
        }
        for (const auto &metric : stats.model_metrics)
            if (!telemetry(metric.first) &&
                std::find(priority.begin(), priority.end(), metric.first) == priority.end())
                signals.push_back(metric);
        if (stats.model_metrics.empty()) {
            signals = {{"mse", stats.mse_loss},
                       {"KL", stats.kl_divergence},
                       {"Wasserstein", stats.wasserstein},
                       {"entropy", stats.entropy_diff},
                       {"moments", stats.moment_mismatch},
                       {"spatial", stats.spatial_coherence},
                       {"temporal", stats.temporal_consistency}};
        }
        const auto short_name = [](const std::string &name) {
            if (name == "epsilon_mse_ratio" || name == "epsilon_ratio")
                return std::string("eps/zero");
            if (name == "epsilon_cosine")
                return std::string("eps.cos");
            if (name == "epsilon_rms")
                return std::string("eps.rms");
            if (name == "epsilon_zero_mse")
                return std::string("zero.mse");
            if (name == "last_validation_epsilon_ratio")
                return std::string("val.eps/zero");
            if (name == "last_validation_epsilon_mse_unweighted")
                return std::string("val.eps.mse");
            return name;
        };
        const int available = std::max(0, footer_row - row);
        const auto debug_status = std::atomic_load(&runtime_config_)->debugJsonStatus();
        const bool full_tail = height >= 32 && available >= 6 + (debug_status.empty() ? 0 : 1);
        const int tail_rows =
            std::min(available, (full_tail ? 6 : 5) + (debug_status.empty() ? 0 : 1));
        const int component_columns = width >= 76 && width < 120 ? 2 : 1;
        const int max_component_rows = std::min<int>(
            height >= 40 ? 10 : 4,
            ordered_components.empty()
                ? 0
                : (ordered_components.size() + component_columns - 1) / component_columns + 1);
        const int signal_budget =
            signals.empty() ? 0
                            : std::min(height >= 40 ? 8 : 5,
                                       std::max(0, available - tail_rows - max_component_rows));
        if (signal_budget > 0) {
            emit("MODEL SIGNALS [M: all " + std::to_string(signals.size()) + "]", 95);
            std::string line;
            size_t shown = 0;
            int lines_left = signal_budget - 1;
            const int max_line = std::max(1, width - 5);
            for (const auto &metric : signals) {
                std::ostringstream item;
                item << short_name(metric.first) << "=" << std::setprecision(5) << std::defaultfloat
                     << metric.second;
                const auto value = clipToWidth(item.str(), max_line);
                if (!line.empty() && line.size() + value.size() + 2 > size_t(max_line)) {
                    if (lines_left <= 0)
                        break;
                    emit(line, 0, 4);
                    --lines_left;
                    line.clear();
                }
                if (lines_left <= 0)
                    break;
                if (!line.empty())
                    line += "  ";
                line += value;
                ++shown;
            }
            if (!line.empty() && lines_left > 0)
                emit(line, 0, 4);
            (void)shown; // The M view retains every key and value, including details.
        }
        const int component_budget =
            std::min(max_component_rows, std::max(0, footer_row - row - tail_rows));
        if (component_budget > 0) {
            emit("COMPONENTS charge / ms / MiB [M: details]", 95);
            double total_time = 0.;
            for (const auto &component : ordered_components)
                total_time += component.second.timeMs();
            const int slots = (component_budget - 1) * component_columns;
            const int visible =
                std::min<int>(ordered_components.size(),
                              slots - (int(ordered_components.size()) > slots ? 1 : 0));
            const int cell_width = std::max(1, (width - 8) / component_columns);
            for (int i = 0; i < std::max(0, visible); ++i) {
                if (i % component_columns == 0) {
                    moveCursor(row, 1);
                    clearLine();
                }
                const auto &component = ordered_components[size_t(i)];
                const double percent =
                    total_time > 0 ? component.second.timeMs() * 100. / total_time : 0.;
                moveCursor(row, 4 + (i % component_columns) * cell_width);
                std::ostringstream info;
                if (component_columns == 2) {
                    out() << std::left << std::setw(11) << clipToWidth(component.first, 10)
                          << progressBar(float(percent), 4, false) << ' ';
                    info << std::fixed << std::setprecision(0) << percent << "% "
                         << component.second.timeMs() << "ms "
                         << component.second.memoryBytes() / (1024. * 1024.) << 'M';
                    out() << clipToWidth(info.str(), cell_width - 18);
                } else {
                    out() << std::left << std::setw(21) << clipToWidth(component.first, 20)
                          << progressBar(float(percent), 8, false) << ' ';
                    info << std::fixed << std::setprecision(1) << percent << "% F/B "
                         << component.second.forward_ms << '/' << component.second.backward_ms
                         << "ms RAM " << component.second.memoryBytes() / (1024. * 1024.) << "MiB";
                    out() << clipToWidth(info.str(), cell_width - 32);
                }
                if (i % component_columns == component_columns - 1 || i + 1 == visible)
                    ++row;
            }
            if (visible < int(ordered_components.size()) && slots > 0)
                emit("+" + std::to_string(ordered_components.size() - std::max(0, visible)) +
                         " components [M: all]",
                     90, 4);
        }
        {
            if (row < footer_row) {
                moveCursor(row, 1);
                clearLine();
                const int cell = std::max(1, (width - 8) / 2);
                const float gradients[] = {stats.grad_norm, stats.grad_max};
                const char *labels[] = {"Grad L2 ", "Grad Max "};
                for (int i = 0; i < 2; ++i) {
                    moveCursor(row, 4 + i * cell);
                    const int bar_width = std::max(1, std::min(12, cell - 21));
                    out() << labels[i]
                          << progressBar(std::isfinite(gradients[i])
                                             ? std::abs(gradients[i]) * (i == 0 ? .1f : 1.f)
                                             : 0.f,
                                         bar_width, false)
                          << ' ';
                    std::ostringstream value;
                    value << std::setprecision(4) << gradients[i];
                    out() << clipToWidth(value.str(), std::max(1, cell - 12 - bar_width));
                }
                ++row;
            }
        }
        if (full_tail)
            emit("SYSTEM RESOURCES", 95);
        {
            const double limit_mb = MemoryGuard::instance().getLimit() / (1024. * 1024.);
            std::ostringstream memory;
            memory << stats.memory_used_mb;
            if (limit_mb > 0)
                memory << '/' << std::fixed << std::setprecision(0) << limit_mb;
            memory << " MiB | alloc " << std::fixed << std::setprecision(1)
                   << stats.allocator_memory_mb << " MiB | params " << stats.total_params;
            if (row < footer_row) {
                moveCursor(row++, 4);
                clearLine();
                const int bar_width = std::max(1, std::min(10, width - 58));
                out() << "RAM "
                      << progressBar(limit_mb > 0 ? float(stats.memory_used_mb * 100. / limit_mb)
                                                  : 0.f,
                                     bar_width, false)
                      << ' ' << clipToWidth(memory.str(), std::max(1, width - 11 - bar_width));
            }
        }
        emit("TRAINING INFO", 95);
        {
            std::ostringstream training;
            const char *names[] = {"SGD",   "ADAM",  "ADAMW",   "LION", "ADAFACTOR",
                                   "RADAM", "NADAM", "RMSPROP", "LAMB"};
            training << "LR=" << std::scientific << std::setprecision(3) << stats.learning_rate
                     << " | " << names[std::clamp(stats.opt_type, 0, 8)]
                     << " step=" << stats.opt_step;
            emit(training.str(), 93, 4);
        }
        {
            std::ostringstream timing;
            timing << "Batch " << stats.batch_time_ms << " ms | " << std::fixed
                   << std::setprecision(2) << stats.batches_per_sec
                   << " batch/s | t=" << std::setprecision(0) << stats.timestep;
            emit(timing.str(), 0, 4);
        }
        if (!debug_status.empty())
            emit(debug_status, 96);
        const int log_rows = std::min(6, std::max(0, footer_row - row - 1));
        if (log_rows > 0) {
            emit("LOGS", 95);
            std::vector<std::string> tail;
            {
                std::lock_guard<std::mutex> lock(log_mutex_);
                const size_t count = std::min(log_lines_.size(), size_t(log_rows));
                tail.assign(log_lines_.end() - count, log_lines_.end());
            }
            for (const auto &text : tail)
                emit(text, 0, 4);
        }
        for (int i = row; i < footer_row; ++i) {
            moveCursor(i, 1);
            clearLine();
        }
        moveCursor(footer_row, 2);
        clearLine();
        std::string footer;
        if (safe_stop_pending_.load())
            footer = "Stopping safely: checkpoint in progress...";
        else {
            const auto state = static_cast<VizActionState>(viz_action_state_.load());
            const char *action = state == VizActionState::Ready     ? "[V] Open Viz"
                                 : state == VizActionState::Active  ? "Viz: active"
                                 : state == VizActionState::Opening ? "Viz: opening..."
                                                                    : "Viz: unavailable";
            footer = "[M] Metrics | " + std::string(action) +
                     " [H]Help [C]Config [G]Graph [D]JSON | Ctrl+C: stop";
            if (width < 90)
                footer = "[M]Metrics [V]Viz [H]Help [C]Config [G]Graph | Ctrl+C: stop";
        }
        out() << colorText(clipToWidth(footer, std::max(0, width - 3)), 96) << std::flush;
    }

    // Appelé depuis un thread de capture stdout/stderr.
    void appendLogChunk(const std::string &chunk) {
        if (chunk.empty())
            return;
        std::lock_guard<std::mutex> lk(log_mutex_);
        log_partial_ += chunk;

        // Split en lignes complètes, conserver le fragment final.
        auto lines = splitLinesKeepNoNewline(log_partial_);
        if (lines.empty())
            return;

        // Si le chunk ne se termine pas par \n, la dernière entrée est partielle.
        const bool ends_with_newline = (!log_partial_.empty() && (log_partial_.back() == '\n'));
        const size_t full_count = ends_with_newline ? lines.size() : (lines.size() - 1);

        for (size_t i = 0; i < full_count; ++i) {
            std::string line = rtrimNewlines(lines[i]);
            if (line.empty())
                continue;
            log_lines_.push_back(line);
        }
        while (log_lines_.size() > log_max_lines_) {
            log_lines_.pop_front();
        }

        if (ends_with_newline) {
            log_partial_.clear();
        } else {
            log_partial_ = lines.back();
        }
    }
};
