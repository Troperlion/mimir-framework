#pragma once
#include "../BrandAssets.hpp"
#include <QApplication>
#include <QIcon>
#include <QImage>
#include <QPixmap>

namespace mimir::viz::desktop {
inline void configureQtDesktopIdentity(QApplication &app) {
    app.setApplicationName("mimir");
    app.setApplicationDisplayName(QString::fromUtf8("Mímir"));
    app.setDesktopFileName("mimir");
    const auto &brand = Mimir::Viz::mimirIconRaster();
    const QImage icon(brand.rgba, int(brand.width), int(brand.height), int(brand.width * 4),
                      QImage::Format_RGBA8888);
    app.setWindowIcon(QIcon(QPixmap::fromImage(icon)));
}
}
