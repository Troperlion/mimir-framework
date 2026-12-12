// Exercise the real host bootstrap without adding test switches to the product.
#include "viz/backends/QtDesktopIdentity.hpp"
#include "test_utils.hpp"

int main(int argc, char **argv) {
    QApplication application(argc, argv);
    mimir::viz::desktop::configureQtDesktopIdentity(application);
    TASSERT_TRUE(application.applicationName() == "mimir");
    TASSERT_TRUE(application.applicationDisplayName() == QString::fromUtf8("Mímir"));
    TASSERT_TRUE(application.desktopFileName() == "mimir");
    TASSERT_TRUE(!application.windowIcon().isNull());
    const auto image = application.windowIcon().pixmap(256, 256).toImage();
    const auto color = image.pixelColor(64, 128);
    TASSERT_TRUE(color.red() == 98 && color.green() == 214 && color.blue() == 168);
    std::cout
        << "QT_DESKTOP_IDENTITY_OK mimir desktop ID, Mímir display name and canonical SVG icon\n";
}
