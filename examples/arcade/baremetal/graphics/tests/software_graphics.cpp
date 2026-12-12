#include <SFML/Graphics.hpp>
#include <cassert>
#include <iostream>

int main(int argc,char** argv){
    assert(argc==2);
    if(std::string(argv[1])=="--require-framebuffer"){
        setenv("MIMIR_ARCADE_BAREMETAL","1",1);
        try{sf::RenderWindow invisible(sf::VideoMode({320,200}),"missing framebuffer");}
        catch(const std::runtime_error& error){
            assert(std::string(error.what()).find("linear RGB framebuffer")!=std::string::npos);
            std::cout<<"MISSING_FRAMEBUFFER_REJECTED_OK\n";return 0;
        }
        assert(false&&"Standalone mode must reject invisible offscreen fallback");
    }
    sf::RenderWindow window(sf::VideoMode({320,200}),"software framebuffer regression");
    window.clear({12,16,24});
    sf::RectangleShape box({120,70});box.setPosition({10,10});box.setFillColor({50,220,180});window.draw(box);
    sf::CircleShape disk(25);disk.setPosition({200,20});disk.setFillColor({230,100,80});window.draw(disk);
    sf::ConvexShape triangle(3);triangle.setPoint(0,{150,10});triangle.setPoint(1,{180,70});triangle.setPoint(2,{130,70});triangle.setFillColor({90,120,240});window.draw(triangle);
    sf::RectangleShape alpha({20,20});alpha.setPosition({15,15});alpha.setFillColor({250,20,20,128});window.draw(alpha);
    sf::Font font;assert(font.openFromFile("font-is-embedded"));
    const std::string label="Mímir ÉCHECS œ ♔♕♖♗♘♙";
    sf::Text text(font,sf::String::fromUtf8(label.begin(),label.end()),17);text.setPosition({10,100});window.draw(text);
    const auto& pixels=window.pixels();
    assert(pixels[20*320+40].g==220);
    assert(pixels[45*320+225].r==230);
    assert(pixels[40*320+155].b==240);
    assert(pixels[20*320+20].r>140&&pixels[20*320+20].g>100&&pixels[20*320+20].g<140);
    unsigned textPixels=0;
    for(unsigned y=100;y<125;++y)for(unsigned x=0;x<320;++x)if(pixels[y*320+x].r>100)++textPixels;
    assert(textPixels>300);
    for(unsigned c:{0xe9u,0x153u,0x2654u,0x265fu}){const auto& g=arcade_font::lookup(c);assert(g.codepoint==c&&g.width&&g.height);}
    // These are the physical PS/2 codes supplied by the standalone runtime.
    for(unsigned code:{0x3bu,0x40u,0x44u,0x14bu,0x14du,0x148u,0x150u,0x39u,0x0fu}){
        arcade_platform::InputEvent input{};input.kind=1;input.code=code;
        auto press=sf::eventFromPlatform(input,{});assert(press&&press->is<sf::Event::KeyPressed>());
        assert(unsigned(press->getIf<sf::Event::KeyPressed>()->code)==code);
        assert(sf::Keyboard::isKeyPressed(sf::Keyboard::Key(code)));
        input.kind=2;auto release=sf::eventFromPlatform(input,{});assert(release&&release->is<sf::Event::KeyReleased>());
        assert(!sf::Keyboard::isKeyPressed(sf::Keyboard::Key(code)));
    }
    arcade_platform::InputEvent mouse{};mouse.kind=4;mouse.code=0;
    auto click=sf::eventFromPlatform(mouse,{640,410});auto* button=click->getIf<sf::Event::MouseButtonPressed>();
    assert(button&&button->button==sf::Mouse::Button::Left&&button->position.x==640&&button->position.y==410);
    sf::Texture capture(window.getSize());capture.update(window);assert(capture.copyToImage().saveToFile(argv[1]));
    std::cout<<"SOFTWARE_GRAPHICS_OK polygons alpha Unicode_chess PNG PS2_keys mouse_buttons\n";
}
