#include "shared.hpp"
#include <iterator>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace hearsay {
namespace {
using Phrases = vector<string>;

// EDIT HERE. Group, command ID, key chord or exact menu path, then spoken examples.
// The first list is embedded and matched literally. The optional second list is exact-only.
Definition keys(string group, string id, string chord, Phrases words, Phrases exact={}, bool semantic=true) {
    return {{Kind::Shortcut, id, group, chord, {}}, std::move(words), semantic, std::move(exact)};
}
Definition menu(string group, string id, string path, Phrases words, Phrases exact={}) {
    return {{Kind::Menu, id, group, path, {}}, std::move(words), true, std::move(exact)};
}
Definition simple(Kind kind, string group, string id, string value, Phrases words, Phrases exact={}) {
    return {{kind, id, group, value, {}}, std::move(words), true, std::move(exact)};
}

// App aliases are matched as complete names. No guessed bundle IDs for unknown apps.
} // namespace
const vector<App> apps{
    {"safari", "com.apple.Safari", "Safari", {"apple safari"}},
    {"safari", "com.apple.SafariTechnologyPreview", "Safari Technology Preview", {}},
    {"chrome", "com.google.Chrome", "Google Chrome", {"chrome", "chrome browser", "google chrome browser"}},
    {"chromium", "org.chromium.Chromium", "Chromium", {"chromium browser", "chrome yum", "chrome ium"}},
    {"brave", "com.brave.Browser", "Brave Browser", {"brave"}},
    {"edge", "com.microsoft.edgemac", "Microsoft Edge", {"edge"}},
    {"firefox", "org.mozilla.firefox", "Firefox", {"mozilla firefox", "firefox browser"}},
    {"arc", "company.thebrowser.Browser", "Arc", {"arc browser"}},
    {"finder", "com.apple.finder", "Finder", {}},
    {"terminal", "com.apple.Terminal", "Terminal", {"apple terminal"}},
    {"iterm", "com.googlecode.iterm2", "iTerm", {"iterm2", "i term", "i term two"}},
    {"ghostty", "com.mitchellh.ghostty", "Ghostty", {"ghost tea"}},
    {"warp", "dev.warp.Warp-Stable", "Warp", {}},
    {"vscode", "com.microsoft.VSCode", "Visual Studio Code", {"vs code", "vscode"}},
    {"cursor", "com.todesktop.230313mzl4w4u92", "Cursor", {}},
    {"phpstorm", "com.jetbrains.PhpStorm", "PhpStorm", {"php storm"}},
    {"xcode", "com.apple.dt.Xcode", "Xcode", {"x code"}},
    {"messages", "com.apple.MobileSMS", "Messages", {"imessage"}},
    {"mail", "com.apple.mail", "Mail", {"apple mail"}},
    {"notes", "com.apple.Notes", "Notes", {"apple notes"}},
    {"calendar", "com.apple.iCal", "Calendar", {"apple calendar"}},
    {"slack", "com.tinyspeck.slackmacgap", "Slack", {}},
    {"discord", "com.hnc.Discord", "Discord", {}},
    {"whatsapp", "net.whatsapp.WhatsApp", "WhatsApp", {"whats app"}},
    {"spotify", "com.spotify.client", "Spotify", {}},
    {"music", "com.apple.Music", "Music", {"apple music"}},
    {"quicktime", "com.apple.QuickTimePlayerX", "QuickTime Player", {"quicktime", "quick time"}},
    {"preview", "com.apple.Preview", "Preview", {}},
    {"settings", "com.apple.systempreferences", "System Settings", {"system preferences", "mac settings"}},
    {"activity", "com.apple.ActivityMonitor", "Activity Monitor", {"activity manager", "task manager"}},
    {"calculator", "com.apple.calculator", "Calculator", {}},
    {"textedit", "com.apple.TextEdit", "TextEdit", {"text edit"}},
    {"photos", "com.apple.Photos", "Photos", {}},
    {"reminders", "com.apple.reminders", "Reminders", {}},
    {"maps", "com.apple.Maps", "Maps", {}},
    {"facetime", "com.apple.FaceTime", "FaceTime", {"face time"}},
    {"appstore", "com.apple.AppStore", "App Store", {"mac app store"}},
    {"utilities", "com.apple.DiskUtility", "Disk Utility", {}},
    {"utilities", "com.apple.Console", "Console", {}},
    {"utilities", "com.apple.keychainaccess", "Keychain Access", {}},
    {"utilities", "com.apple.FontBook", "Font Book", {}},
    {"utilities", "com.apple.screenshot.launcher", "Screenshot", {}},
    {"utilities", "com.apple.Automator", "Automator", {}},
    {"utilities", "com.apple.shortcuts", "Shortcuts", {}}
};

// Website aliases. Add a lowercase spoken name and a host or host/path here.
// An explicit browser or "website" resolves ambiguous names as websites.
const std::map<string,string> sites{
    // Search and reference
    {"google","google.com"}, {"bing","bing.com"}, {"duckduckgo","duckduckgo.com"},
    {"duck duck go","duckduckgo.com"}, {"wikipedia","en.wikipedia.org"}, {"reddit","reddit.com"},
    {"google maps","maps.google.com"}, {"google translate","translate.google.com"}, {"translate","translate.google.com"},
    {"yahoo","yahoo.com"}, {"weather","weather.com"}, {"internet archive","archive.org"},
    // Video, music and social
    {"youtube","youtube.com"}, {"you tube","youtube.com"}, {"youtube music","music.youtube.com"},
    {"youtube studio","studio.youtube.com"}, {"tiktok","tiktok.com"}, {"tik tok","tiktok.com"},
    {"instagram","instagram.com"}, {"facebook","facebook.com"}, {"twitter","x.com"}, {"x","x.com"},
    {"threads","threads.com"}, {"bluesky","bsky.app"}, {"linkedin","linkedin.com"},
    {"pinterest","pinterest.com"}, {"twitch","twitch.tv"}, {"vimeo","vimeo.com"},
    {"spotify","open.spotify.com"}, {"soundcloud","soundcloud.com"}, {"apple music","music.apple.com"},
    {"netflix","netflix.com"}, {"hulu","hulu.com"}, {"disney plus","disneyplus.com"},
    {"prime video","primevideo.com"}, {"crunchyroll","crunchyroll.com"}, {"hbo max","hbomax.com"},
    // Communication and work
    {"gmail","mail.google.com"}, {"google mail","mail.google.com"}, {"outlook","outlook.live.com"},
    {"icloud","icloud.com"}, {"google drive","drive.google.com"}, {"drive","drive.google.com"},
    {"google docs","docs.google.com"}, {"google sheets","sheets.google.com"}, {"google slides","slides.google.com"},
    {"google calendar","calendar.google.com"}, {"google photos","photos.google.com"}, {"google meet","meet.google.com"},
    {"discord","discord.com/app"}, {"whatsapp","web.whatsapp.com"}, {"whatsapp web","web.whatsapp.com"},
    {"slack","app.slack.com"}, {"telegram","web.telegram.org"}, {"zoom","zoom.us"},
    {"teams","teams.microsoft.com"}, {"dropbox","dropbox.com"}, {"notion","notion.so"}, {"figma","figma.com"},
    {"canva","canva.com"}, {"trello","trello.com"}, {"linear","linear.app"}, {"jira","jira.atlassian.com"},
    // Development and AI
    {"github","github.com"}, {"git hub","github.com"}, {"gitlab","gitlab.com"}, {"bitbucket","bitbucket.org"},
    {"stack overflow","stackoverflow.com"}, {"stackoverflow","stackoverflow.com"}, {"npm","npmjs.com"},
    {"hacker news","news.ycombinator.com"}, {"mdn","developer.mozilla.org"}, {"apple developer","developer.apple.com"},
    {"docker hub","hub.docker.com"}, {"vercel","vercel.com"}, {"cloudflare","dash.cloudflare.com"},
    {"openai","openai.com"}, {"open ai","openai.com"}, {"chatgpt","chatgpt.com"}, {"chat gpt","chatgpt.com"},
    {"claude","claude.ai"}, {"gemini","gemini.google.com"}, {"perplexity","perplexity.ai"},
    {"hugging face","huggingface.co"}, {"openrouter","openrouter.ai"}, {"open router","openrouter.ai"},
    // Shopping, travel and news
    {"amazon","amazon.com"}, {"ebay","ebay.com"}, {"etsy","etsy.com"}, {"apple","apple.com"},
    {"best buy","bestbuy.com"}, {"walmart","walmart.com"}, {"airbnb","airbnb.com"},
    {"google flights","google.com/travel/flights"}, {"booking","booking.com"}, {"bbc","bbc.com"},
    {"cnn","cnn.com"}, {"the verge","theverge.com"}, {"new york times","nytimes.com"}
};
const vector<string>& appFamilies(const string& group) {
    static const std::map<string,vector<string>> families{
        {"safari",{"browser"}},{"firefox",{"browser"}},{"arc",{"browser"}},
        {"chrome",{"browser","chromium-family"}},{"chromium",{"browser","chromium-family"}},
        {"edge",{"browser","chromium-family"}},{"brave",{"browser","chromium-family"}},
        {"terminal",{"terminals"}},{"iterm",{"terminals"}},{"warp",{"terminals"}},{"ghostty",{"terminals"}},
        {"vscode",{"code"}},{"cursor",{"code"}}
    };
    static const vector<string> empty;
    auto it=families.find(group);
    return it==families.end() ? empty : it->second;
}
bool browser(const string& group) {
    const auto& scopes=appFamilies(group);
    return std::find(scopes.begin(),scopes.end(),"browser")!=scopes.end();
}
const App* namedApp(const string& name) {
    static const auto byName=[] {
        std::map<string,const App*> names;
        for (const auto& app:apps) {
            names.emplace(normalize(app.name),&app);
            for (const auto& alias:app.aliases) names.emplace(alias,&app);
        }
        return names;
    }();
    auto found=byName.find(name);
    return found==byName.end() ? nullptr : found->second;
}

string appGroup(const string& bundle) {
    for (const auto& app : apps) if (bundle==app.bundle) return app.group;
    return {};
}
string browserName(const string& bundle) {
    for (const auto& app : apps) if (bundle==app.bundle && browser(app.group)) return app.name;
    return {};
}
string appBundle(const string& name) {
    if (auto app=namedApp(normalize(name))) return app->bundle;
    return {};
}

// Decoding hints, never command aliases. Include easily confused ordinary
// words so a stronger command vocabulary does not force every utterance to match.
const std::map<string,vector<string>> zipformerHints{
    {"general", {
        "tab", "new tab", "open tab", "press tab", "open a new tab", "close tab",
        "brave", "open brave", "brave browser", "terminal", "safari", "spotlight",
        "chromium", "google chrome", "finder", "browser", "open safari", "open chromium",
        "scroll down", "scroll up", "auto scroll", "auto scroll down",
        "stop scrolling", "new window", "press", "close", "stop", "command", "shift",
        "enter dictation", "exit dictation", "submit dictation",
        "settings", "activity monitor", "desktop", "quit", "youtube", "github", "tiktok",
        "firefox", "open", "safari browser", "breathe", "tap", "no", "never", "not"
    }},
    {"browser", {
        "bookmark", "bookmarks", "private window", "address bar", "restore tab",
        "next tab", "previous tab", "incognito", "reload page", "history",
        "downloads", "new tab", "close tab"
    }},
    {"finder", {
        "new folder", "go to folder", "parent folder", "open selection", "duplicate",
        "rename", "get info", "move to trash", "toggle hidden files"
    }},
    {"terminal", {
        "clear terminal", "clear scrollback", "split pane", "close split", "next tab",
        "previous tab", "interrupt process", "start of line", "end of line", "clear line"
    }}
};

static vector<Definition> buildCatalog() {
    // The same intent can have different IDs and shortcuts in each app.
    const Phrases newTab{"tab","new tab","open a new tab","open tab","another tab",
                         "create tab","add a tab","newtab","open more tabs","bring up a fresh tab"};
    auto newWindow=[](const string& context) {
        return Phrases{"new window","open a new window","open window","another window",
                       "create window","new "+context+" window"};
    };
    const Phrases restoreTab{"restore tab","reopen tab","recover tab","undo close tab","bring back tab",
                             "reopen closed tab","bring back that tab",
                             "undo closing the tab","restore last closed tab","restore my last tab",
                             "restored tab","recover my most recently closed tab"};
    vector<Definition> catalog{
        // Session and contextual actions.
        simple(Kind::Stop,"control","control.stop","",{"stop","cancel","abort","stop it","quit it"},
            {"cancel right now","stop now"}),
        simple(Kind::Stop,"control","scroll.stop","scroll",{"stop scrolling","stop auto scroll","cancel scrolling","end auto scroll","stop auto scrolling"},
            {"stop scrolling for me","end auto scroll for me","end auto scroll real quick","cancel scrolling for me"}),
        simple(Kind::Pause,"control","control.pause","",{"pause","hold on","pause scrolling","pause auto scroll","pause the scroll"},
            {"pause the scroll right now","just pause auto scroll","pause auto scroll now"}),
        simple(Kind::Resume,"control","control.resume","",{"resume","continue","resume scrolling","keep scrolling","continue scrolling"},
            {"resume real quick","resume scrolling for me"}),
        simple(Kind::Reverse,"control","scroll.reverse","",{"reverse","reverse direction","scroll the other way","change direction","reverse scrolling"},
            {"change direction for me"}),
        simple(Kind::Speed,"control","scroll.faster","faster",{"faster","speed up","scroll faster","go faster","a little faster"},
            {"go faster right now"}),
        simple(Kind::Speed,"control","scroll.slower","slower",{"slower","slow down","scroll slower","go slower","a little slower"},
            {"just scroll slower","scroll slower now","scroll slower for me"}),
        simple(Kind::Repeat,"control","history.repeat","",{"again","do that again","repeat that","number more","one more time","repeat"},
            {"one more time for me","repeat now"}),
        simple(Kind::Undo,"control","history.undo","",{"undo that","take that back","reverse that","undo last action","undo what you did"}),
        simple(Kind::Restore,"control","history.restore","",{"put it back","restore it","put that back","back to where it was","restore previous value"},
            {"restore previous value here","restore it real quick"}),
        simple(Kind::Extend,"control","scroll.extend","",{"add time","extend the scroll","add more time","extend by","keep scrolling for"}),
        simple(Kind::OpenApp,"applications","app.browser","@default",{"browser","open browser","default browser","launch the browser","open default browser"},
            {"browser here","browser for me","open default browser now","default browser now"}),
        simple(Kind::OpenSite,"websites","website.open","",{"open website","visit website","go to website","show website","launch website"}),
        simple(Kind::Type,"keyboard","keyboard.type","",{"type text","type this text","type out text","enter some text","type these words"}),
        simple(Kind::Search,"search","search","",{"search for query","look up query","search the web for query","google query","find query online"}),
        keys("keyboard","keyboard.press","",{"press tab","press space","press backspace","press key","hit key","press the key","push key","press keyboard shortcut"}),
        keys("chromium-family","tab.number","",{"switch to tab number","go to tab number","tab number","select tab number","jump to tab number"}),
        // macOS defaults: support.apple.com/en-us/102650
        keys("system","system.spotlight","cmd+space",{"spotlight","open spotlight","show spotlight","launch spotlight","spotlight search"},
            {"launch spotlight now","spotlight here"}),
        menu("system","system.sleep","Apple/Sleep",{"sleep my mac","put the mac to sleep","sleep the computer","put my macbook to sleep","put my computer to sleep"},
            {"just put my computer to sleep","just put the mac to sleep","just put my macbook to sleep"}),
        keys("desktops","desktop.left","ctrl+left",{"previous desktop","desktop left","switch to the desktop on the left","move one space left","go to the previous desktop"},
            {"move one space left here","switch to the desktop on the left for me","go to the previous desktop for me","switch to the desktop on the left right now"}),
        keys("desktops","desktop.right","ctrl+right",{"next desktop","desktop right","switch to the desktop on the right","move one space right","go to the next desktop"},
            {"switch to the desktop on the right here","next desktop real quick","move one space right right now"}),
        keys("desktops","desktop.show","f11",{"show desktop"},
            {"show desktop for me"}),
        keys("desktops","desktop.overview","ctrl+up",{"mission control","show all windows","open mission control","show desktops","show spaces"},
            {"just show all windows","show all windows real quick","show desktops for me"}),
        keys("desktops","desktop.app","ctrl+down",{"app expose","show application windows","show app windows","current app windows","show windows for this app"},
            {"app expose right now","current app windows here"}),
        keys("windows","window.next","cmd+grave",{"next window","cycle windows","switch windows","other window","next app window"}),
        keys("windows","window.minimize","cmd+m",{"minimize window","minimize this","minimize","minimize this window","send window to dock"},
            {"send window to dock now"}),
        simple(Kind::Window,"windows","window.fullscreen","fullscreen",{"fullscreen","full screen","enter fullscreen","enter full screen"},
            {"just fullscreen"}),
        simple(Kind::Window,"windows","window.exitFullscreen","exitFullscreen",{"exit fullscreen","exit full screen"}),
        keys("windows","window.toggleFullscreen","ctrl+cmd+f",{"toggle fullscreen","toggle full screen"}),
        simple(Kind::Window,"windows","window.zoom","zoom",{"maximize window","zoom window","maximize this window","fill screen","maximize"},
            {"zoom window for me"}),
        simple(Kind::Window,"windows","window.close","close",{"close window","close the window","close this window","close current window","dismiss window"},
            {"close the window here","close current window here"}),
        keys("applications","app.settings","cmd+,",{"open settings","app settings","preferences","open preferences","settings","show settings","open browser settings"},
            {"show settings for me","settings right now","open preferences right now","open browser settings right now","show settings here"}),
        keys("applications","app.hide","cmd+h",{"hide app","hide this","hide this app","hide window","hide application"},
            {"hide this here","hide window now","hide app for me","hide window right now"}),
        keys("applications","app.hideOthers","cmd+alt+h",{"hide other apps","hide everything else","hide others","hide the other windows","hide all other apps"},
            {"hide all other apps right now","just hide the other windows","hide other apps real quick","hide the other windows right now"}),
        keys("applications","app.previous","cmd+tab",{"previous app","switch apps","switch back","last application","go back to the last app","switch app","last app"},
            {"last application real quick","just switch apps","last app for me"}),
        keys("applications","app.quit","cmd+q",{"quit current"},{},false),
        keys("files","file.open","cmd+o",{"open file","open a file","file picker","choose a file","open document"},
            {"open a file here","open document right now","choose a file right now","open file right now"}),
        keys("files","file.save","cmd+s",{"save","save file","save this","save changes","save document"},
            {"save document for me","save this here","just save changes"}),
        keys("files","file.print","cmd+p",{"print","print this","open print dialog","print page","print document"},
            {"print document real quick","just open print dialog","print right now"}),
        keys("screenshots","capture.screen","cmd+shift+3",{"take a screenshot","capture screen","screenshot","screenshot the whole screen","take screenshot","capture"},
            {"take a screenshot here"}),
        keys("screenshots","capture.selection","cmd+shift+4",{"capture selection","screenshot selection","screenshot part of the screen","select screenshot area","take a partial screenshot","screenshot mode","capture mode","prepare capture","prep capture"},
            {"prep capture now","take a partial screenshot real quick","prepare capture now","just select screenshot area","prepare capture right now","screenshot part of the screen real quick"}),
        keys("screenshots","capture.toolbar","cmd+shift+5",{"screenshot toolbar","open screenshot controls","show capture options","screenshot options","open screen recording controls"},
            {"just show capture options","show capture options real quick","screenshot toolbar for me"}),
        // Editing and clipboard
        keys("clipboard","clipboard.copy","cmd+c",{"copy","copy that","copy selection","copy this","copy selected text"},
            {"just copy this","just copy selected text"}),
        keys("clipboard","clipboard.cut","cmd+x",{"cut","cut that","cut selection","cut this","cut selected text"},
            {"cut selection right now"}),
        keys("clipboard","clipboard.paste","cmd+v",{"paste","paste it","paste here","paste clipboard","paste that"},
            {"paste clipboard here","paste it right now"}),
        keys("clipboard","clipboard.plain","alt+shift+cmd+v",{"paste plain text","paste without formatting","paste and match style","paste as text","paste unformatted"},
            {"paste plain text real quick","paste plain text here"}),
        keys("editing","edit.undo","cmd+z",{"undo","undo edit","undo last change","undo typing","revert last edit"},
            {"revert last edit right now"}),
        keys("editing","edit.redo","cmd+shift+z",{"redo","redo that","redo typing","redo last change","redo edit"},
            {"redo that now","just redo edit"}),
        keys("editing","edit.selectAll","cmd+a",{"select all","select everything","highlight everything","select all text","highlight all"},
            {"highlight everything for me","select everything here","select all now","highlight everything right now","highlight everything real quick"}),
        keys("editing","edit.previousWord","alt+shift+left",{"select previous word","select the previous word","highlight last word","select word left","select last word"},
            {"just highlight last word","select word left right now"}),
        keys("editing","edit.nextWord","alt+shift+right",{"select next word","select the next word","highlight next word","select word right","select following word"},
            {"highlight next word real quick","select word right here"}),
        keys("editing","edit.lineStart","cmd+left",{"start of line","go to line start","beginning of line","go to the start of the line","move to line start"},
            {"go to the start of the line real quick","beginning of line for me","beginning of line here","just start of line"}),
        keys("editing","edit.lineEnd","cmd+right",{"end of line","go to line end","end of this line","go to the end of the line","move to line end"},
            {"move to line end real quick","go to the end of the line here"}),
        keys("editing","edit.deleteWord","alt+delete",{"delete word","delete previous word","erase last word","delete last word","remove previous word"},
            {"delete previous word right now"}),
        keys("editing","edit.delete","delete",{"delete","delete that","backspace","erase selection","delete selection"},
            {"backspace right now","delete selection right now"}),
        keys("editing","edit.bold","cmd+b",{"bold","make bold","bold this","toggle bold","bold selection"},
            {"bold this right now","just toggle bold","just bold selection","just bold this"}),
        keys("editing","edit.italic","cmd+i",{"italic","italicize","toggle italics","make italic","italicize selection"},
            {"italic real quick","italicize selection real quick","just italic","italicize selection for me"}),
        keys("editing","edit.underline","cmd+u",{"underline","underline that","toggle underline","underline selection","underline this"},
            {"toggle underline here"}),
        keys("navigation","nav.find","cmd+f",{"find","find text","find in page","search this page","open find"},
            {"find text here"}),
        keys("navigation","nav.next","cmd+g",{"find next","next result","next match","next occurrence","go to next result"},
            {"go to next result real quick","find next now"}),
        keys("navigation","nav.previous","cmd+shift+g",{"find previous","previous result","previous match","previous occurrence","go to previous result"}),
        keys("navigation","nav.pageDown","pagedown",{"page down","one page down","scroll a page down","next page down","down a page"},
            {"next page down right now","one page down now","scroll a page down now","down a page now","just scroll a page down","scroll a page down real quick"}),
        keys("navigation","nav.pageUp","pageup",{"page up","one page up","scroll a page up","previous page up","up a page"},
            {"previous page up here","scroll a page up here"}),
        keys("navigation","nav.top","home",{"scroll to top","top of page","go to top","scroll all the way up","go to the top","top"},
            {"scroll all the way up now","scroll all the way up here","go to the top right now"}),
        keys("navigation","nav.bottom","end",{"scroll to bottom","bottom of page","go to bottom","scroll all the way down","go to the bottom","bottom"},
            {"go to bottom for me","go to bottom here","scroll to bottom right now","scroll to bottom now"}),
        keys("keyboard","keyboard.up","up",{"arrow up"}),
        keys("keyboard","keyboard.down","down",{"arrow down"},
            {"arrow down here"}),
        keys("keyboard","keyboard.left","left",{"arrow left"},
            {"arrow left real quick"}),
        keys("keyboard","keyboard.right","right",{"arrow right"}),
        keys("keyboard","keyboard.escape","escape",{"escape","press escape","hit escape","escape key","press esc"}),
        keys("keyboard","keyboard.return","return",{"enter","press enter","hit return","return key","press return"},
            {"return key real quick","just return key","just press return","enter now","enter here"}),
        simple(Kind::Click,"mouse","mouse.click","left",{"click","left click","click here","click there","single click"},
            {"click here now","click there right now","click there here","just single click"}),
        simple(Kind::Click,"mouse","mouse.double","double",{"double click","click twice","double click here","double click there","double tap"},
            {"double click here here"}),
        simple(Kind::Click,"mouse","mouse.right","right",{"right click","right click here","right click there","context menu","secondary click"},
            {"right click here for me","right click here real quick","secondary click right now","right click here right now"}),
        simple(Kind::Media,"media","media.play","play",{"play pause","toggle playback","pause music","play music","play or pause"},
            {"play or pause right now","toggle playback right now"}),
        simple(Kind::Media,"media","media.next","next",{"next song","skip song","next track","skip track","skip this song"},
            {"just skip this song"}),
        simple(Kind::Media,"media","media.previous","previous",{"previous song","last track","previous track","go back a song","last song"},
            {"just last track","last track now","last song for me","go back a song for me","go back a song here","previous track real quick","last song now"}),
        simple(Kind::Media,"media","volume.up","louder",{"volume up","turn it up","turn the volume up","increase volume","louder"},
            {"turn the volume up for me"}),
        simple(Kind::Media,"media","volume.down","quieter",{"volume down","turn it down","turn the volume down","lower volume","quieter"},
            {"turn the volume down here","lower volume real quick"}),
        simple(Kind::Media,"media","volume.mute","mute",{"mute","mute sound","mute audio","mute volume","mute the speakers"},
            {"mute the speakers right now","mute audio real quick","mute sound real quick","just mute the speakers"}),
        simple(Kind::Media,"media","volume.unmute","unmute",{"unmute","unmute sound","unmute audio","restore sound","unmute the speakers"},
            {"unmute real quick","unmute sound now"}),
        simple(Kind::Media,"system","brightness.up","brighter",{"brightness up","brighter","increase brightness","brighten screen","make the screen brighter"}),
        simple(Kind::Media,"system","brightness.down","dimmer",{"brightness down","dimmer","decrease brightness","dim screen","make the screen darker"},
            {"decrease brightness real quick","dim screen now","make the screen darker for me"}),
        // Browser shortcuts common to the standard tabbed Mac browsers.
        keys("browser","tab.first","cmd+1",{"first tab","go to first tab"},
            {"go to first tab real quick"}),
        keys("browser","tab.new","cmd+t",newTab,
            {"new tab real quick","open tab here","tab right now","newtab here","open a new tab now"}),
        simple(Kind::Window,"browser","tab.closeAll","close",{"close all tabs","close every tab","close all the tabs","close all my tabs","dismiss every tab"},
            {"close every tab now"}),
        keys("browser","tab.close","cmd+w",{"close tab","close this tab","close the tab","close current tab","dismiss tab"},
            {"close current tab right now","close current tab real quick"}),
        keys("browser","tab.restore","cmd+shift+t",restoreTab,
            {"undo close tab now","just undo close tab","bring back tab right now","restored tab real quick","bring back that tab here","undo closing the tab right now","restore my last tab for me"}),
        keys("browser","browser.window","cmd+n",newWindow("browser"),
            {"another window for me","open window right now","new window now","another window real quick","new window real quick","another window right now"}),
        keys("browser","browser.private","cmd+shift+n",{"incognito","private browsing","new private window","incognito window","open private window","private window"},
            {"just private window"}),
        keys("browser","browser.address","cmd+l",{"address bar","focus address bar","go to address bar","select url","select address","url bar"},
            {"focus address bar here","url bar real quick","just focus address bar"}),
        keys("browser","browser.reload","cmd+r",{"reload","refresh","reload page","refresh this page","reload tab","refresh page"},
            {"just refresh this page","refresh this page for me","refresh page for me"}),
        keys("browser","browser.back","cmd+[",{"back","go back","previous page","navigate back","back one page","go back to the previous page","back to the last page"},
            {"go back to the previous page here","back here","previous page here","go back now","go back to the previous page real quick"}),
        keys("browser","browser.forward","cmd+]",{"forward","go forward","next page","navigate forward","forward one page"},
            {"next page real quick","forward one page for me","navigate forward now","go forward now"}),
        keys("browser","browser.bookmark","cmd+d",{"bookmark","bookmark this","add bookmark","bookmark page","save bookmark"},
            {"save bookmark for me","add bookmark now","bookmark real quick"}),
        keys("browser","browser.zoomIn","cmd+=",{"zoom in","make page bigger","increase zoom","enlarge page","zoom closer"},
            {"just enlarge page","make page bigger now","zoom closer now","just zoom in"}),
        keys("browser","browser.zoomOut","cmd+-",{"zoom out","make page smaller","decrease zoom","shrink page","zoom away"},
            {"zoom away right now","make page smaller for me","just make page smaller"}),
        keys("browser","browser.zoomReset","cmd+0",{"reset zoom","actual size","normal zoom","zoom to actual size","reset page size","zoom reset"},
            {"normal zoom for me","reset zoom for me","normal zoom real quick"}),
        keys("browser","tab.next","ctrl+tab",{"next tab","move to next tab","switch tabs","tab right","switch to the next tab"}),
        keys("browser","tab.previous","ctrl+shift+tab",{"previous tab","tab left","go back a tab","switch to previous tab","move to the previous tab"}),
        // Chromium family, with explicit app routes for browser settings below.
        keys("chromium-family","browser.downloads","cmd+shift+j",{"downloads","show downloads","open downloads","download history","downloads page"},
            {"just download history","download history for me","downloads page right now","show downloads right now"}),
        keys("chromium-family","browser.history","cmd+y",{"history","browser history","show history","open history","browsing history"},
            {"browsing history real quick","history for me","history now"}),
        keys("chromium-family","browser.bookmarks","cmd+alt+b",{"bookmarks","show bookmarks","open bookmarks","bookmark manager","manage bookmarks"},
            {"open bookmarks right now","just manage bookmarks"}),
        keys("chromium-family","browser.bookmarksBar","cmd+shift+b",{"bookmarks bar","toggle bookmarks bar","show bookmarks bar","hide bookmarks bar","favorites bar"},
            {"bookmarks bar real quick","toggle bookmarks bar real quick","bookmarks bar for me"}),
        keys("chromium-family","browser.hardReload","cmd+shift+r",{"hard refresh","force refresh","reload without cache","hard reload","refresh without cache"},
            {"hard refresh for me","just force refresh"}),
        keys("chromium-family","browser.devtools","cmd+alt+i",{"developer tools","open dev tools","toggle devtools","show developer tools","inspect page","dev tools"},
            {"inspect page here","just show developer tools","open dev tools for me","inspect page now"}),
        keys("chromium-family","browser.console","cmd+alt+j",{"javascript console","browser console","open console","show console","developer console"},
            {"show console now","show console right now","javascript console here","javascript console right now","open console for me","javascript console real quick","open console now"}),
        keys("chromium-family","browser.source","cmd+alt+u",{"page source","show source","view page source","source code","view source"},
            {"source code right now","view source for me","page source for me","view page source for me"}),
        keys("browser","tab.last","cmd+9",{"last tab","rightmost tab","switch to last tab","go to the last tab","furthest right tab"},
            {"go to the last tab real quick","furthest right tab right now","just go to the last tab"}),
        keys("chromium-family","browser.home","cmd+shift+h",{"home page","open home page","go to homepage","show home page","go home"},
            {"go to homepage right now","show home page for me"}),
        keys("chromium-family","browser.profiles","cmd+shift+m",{"switch profile","change browser profile","show profiles","open profile menu","switch accounts"},
            {"open profile menu for me","switch profile real quick"}),
        keys("chromium-family","browser.bookmarkAll","cmd+shift+d",{"bookmark all tabs","save all tabs","bookmark these tabs","save tabs to bookmarks","bookmark every tab"},
            {"save all tabs here"}),
        menu("brave","brave.tor","File/New Private Window with Tor",{"new tor window","open tor window","private window with tor","open private window with tor","start tor browsing"},
            {"open tor window now","open tor window real quick"}),
        keys("edge","edge.read","cmd+shift+u",{"read aloud","stop reading aloud","toggle read aloud","read this page aloud","start reading aloud"},
            {"toggle read aloud now","stop reading aloud for me","start reading aloud right now"}),
        // Safari, Firefox and Arc use their own menus or bindings.
        menu("safari","browser.history","History/Show All History",{"history","browser history","show history","open history","browsing history"},
            {"open history real quick"}),
        menu("safari","browser.downloads","View/Show Downloads",{"downloads","show downloads","open downloads","download history","downloads list"},
            {"show downloads now","downloads list right now","open downloads here"}),
        menu("safari","browser.bookmarks","Bookmarks/Show Bookmarks",{"bookmarks","show bookmarks","open bookmarks","bookmarks list","view bookmarks"},
            {"just view bookmarks","show bookmarks real quick","view bookmarks now"}),
        menu("safari","safari.reader","View/Show Reader",{"reader","reader view","show reader","reading mode","open reader"},
            {"open reader here","reading mode here","reading mode real quick","open reader now","show reader right now","reader real quick"}),
        menu("safari","safari.hideReader","View/Hide Reader",{"hide reader","exit reader","close reader","leave reading mode","turn off reader"},
            {"close reader here","leave reading mode real quick","exit reader now"}),
        menu("safari","safari.overview","View/Show Tab Overview",{"tab overview","show tabs","show all tabs","view all tabs","see open tabs"},
            {"show all tabs now","view all tabs here","show tabs right now","view all tabs for me","show all tabs for me"}),
        keys("firefox","browser.private","cmd+shift+p",{"incognito","private browsing","new private window","incognito window","open private window","private window"},
            {"private browsing right now","incognito for me","just open private window","private window for me","just incognito window","incognito window now","incognito right now","private browsing now"}),
        menu("firefox","browser.history","History/Show All History",{"history","browser history","show history","open history","browsing history"},
            {"history for me"}),
        menu("arc","arc.sidebar","View/Show Sidebar",{"show sidebar","open sidebar","expand sidebar","show side bar","view sidebar"},
            {"open sidebar here","open sidebar real quick"}),
        // Finder
        keys("finder","finder.window","cmd+n",newWindow("finder"),
            {"open window here","open a new window real quick","new window here"}),
        keys("finder","finder.tab","cmd+t",newTab,
            {"new tab for me","newtab real quick","bring up a fresh tab real quick","add a tab real quick","open tab right now","open tab real quick","bring up a fresh tab for me","another tab real quick","bring up a fresh tab now"}),
        keys("finder","finder.newFolder","cmd+shift+n",{"new folder","create folder","make a folder","add folder","create a new folder"},
            {"add folder for me","add folder now","new folder real quick","add folder real quick"}),
        keys("finder","finder.group","ctrl+cmd+n",{"new folder with selection","group selected files","put selection in folder","group into folder","make folder from selection"}),
        keys("finder","finder.path","cmd+shift+g",{"go to folder","go to path","open path","enter folder path","jump to folder"},
            {"jump to folder for me","go to path here","enter folder path right now","go to path right now"}),
        keys("finder","finder.parent","cmd+up",{"parent folder","go up a folder","up one folder","go to enclosing folder","enclosing folder","folder up"},
            {"folder up now","up one folder here","parent folder real quick","just folder up","go to enclosing folder here","go up a folder real quick"}),
        keys("finder","finder.open","cmd+down",{"open selection","open it","open selected item","open that","open selected file"},
            {"open it here","open selection here","just open selected item"}),
        keys("finder","finder.duplicate","cmd+d",{"duplicate","duplicate selection","duplicate file","make a copy","duplicate this"},
            {"duplicate this for me","duplicate selection right now","just duplicate file","make a copy real quick","duplicate file now","duplicate real quick"}),
        keys("finder","finder.info","cmd+i",{"get info","file info","show info","item details","show file information","info"},
            {"get info real quick","show file information for me","info real quick"}),
        keys("finder","finder.rename","return",{"rename","rename file","rename this","rename selection","edit file name"},
            {"rename file here","rename selection right now","just rename selection","rename selection real quick"}),
        keys("finder","finder.preview","space",{"quick look","preview selection","preview file","preview this","show preview","preview"},
            {"preview this now","preview file here","show preview real quick","preview this here"}),
        keys("finder","finder.trash","cmd+delete",{"move to trash","trash selection","trash this file","delete selected files","send to trash","trash","delete"},
            {"trash selection here","trash here","send to trash right now","send to trash real quick"}),
        keys("finder","finder.downloads","cmd+alt+l",{"downloads","downloads folder","open downloads","go to downloads","show downloads"},
            {"go to downloads right now","show downloads now"}),
        keys("finder","finder.documents","cmd+shift+o",{"documents","documents folder","open documents","go to documents","show documents"},
            {"go to documents now","show documents for me"}),
        keys("finder","finder.apps","cmd+shift+a",{"applications","applications folder","open applications","go to applications","show applications"},
            {"show applications for me","applications folder now","just show applications"}),
        keys("finder","finder.desktop","cmd+shift+d",{"desktop","desktop folder","open desktop","go to desktop","show desktop folder"}),
        keys("finder","finder.home","cmd+shift+h",{"home folder","go home","open home","my home folder","go to home folder"},
            {"go to home folder right now","go home real quick","just go to home folder","my home folder real quick","my home folder now"}),
        keys("finder","finder.utilities","cmd+shift+u",{"utilities","utilities folder","open utilities","go to utilities","show utilities"},
            {"utilities folder real quick","utilities for me","show utilities now","show utilities right now"}),
        keys("finder","finder.airdrop","cmd+shift+r",{"airdrop","open airdrop","show airdrop","open air drop","go to airdrop"},
            {"go to airdrop right now","go to airdrop real quick","open airdrop for me","go to airdrop here","airdrop now","just airdrop"}),
        keys("finder","finder.hidden","cmd+shift+.",{"toggle hidden files"},{},false),
        keys("finder","finder.icons","cmd+1",{"icon view","show as icons","view as icons","switch to icons","show icons"}),
        keys("finder","finder.list","cmd+2",{"list view","show as list","view as list","switch to list","show list"},
            {"switch to list real quick","show as list real quick"}),
        keys("finder","finder.columns","cmd+3",{"column view","show as columns","view as columns","switch to columns","show columns"},
            {"switch to columns here","show as columns real quick","view as columns now","column view here","show as columns right now"}),
        keys("finder","finder.gallery","cmd+4",{"gallery view","show as gallery","view as gallery","switch to gallery","show gallery"},
            {"show gallery here","gallery view now","switch to gallery real quick"}),
        // Terminal, iTerm and Warp
        keys("terminals","terminal.tab","cmd+t",newTab,
            {"tab real quick","open a new tab here"}),
        keys("terminals","terminal.window","cmd+n",newWindow("terminal"),
            {"open window here","another window now","create window for me"}),
        keys("terminals","terminal.close","cmd+w",{"close tab","close terminal tab","close this tab","close the tab","close current tab"},
            {"just close the tab","close tab for me"}),
        keys("terminal","terminal.clear","cmd+k",{"clear","clear terminal","clear screen","clear scrollback","clear the terminal"},
            {"clear screen real quick","clear scrollback for me","clear screen for me","clear scrollback here"}),
        keys("terminal","terminal.next","ctrl+tab",{"next tab","switch tabs","next terminal tab","tab right","move to next tab"},
            {"just next terminal tab","switch tabs real quick","next terminal tab real quick"}),
        keys("terminal","terminal.previous","ctrl+shift+tab",{"previous tab","go back a tab","previous terminal tab","tab left","move to previous tab"},
            {"go back a tab here","just go back a tab","previous tab real quick"}),
        keys("terminal","terminal.split","cmd+d",{"split window","split pane","split terminal","split this window","split view"},
            {"split this window right now"}),
        keys("terminal","terminal.unsplit","cmd+shift+d",{"close split","remove split","close split pane","unsplit terminal","unsplit window"},
            {"remove split now"}),
        keys("terminal","terminal.overview","cmd+shift+backslash",{"tab overview","show all tabs","overview tabs","show terminal tabs","toggle tab overview"},
            {"tab overview real quick","tab overview now","show all tabs for me","toggle tab overview here","show terminal tabs here"}),
        keys("terminal","terminal.command","cmd+shift+n",{"new command","open command dialog","run command dialog","new terminal command","show new command"},
            {"new terminal command for me"}),
        keys("terminal","terminal.inspect","cmd+i",{"inspector","terminal inspector","open inspector","show inspector","toggle inspector"},
            {"terminal inspector for me","terminal inspector here","show inspector right now","show inspector here","toggle inspector here"}),
        keys("terminal","terminal.cancel","ctrl+c",{"interrupt process","stop terminal command","cancel process","stop current process","interrupt terminal"},
            {"stop current process for me","interrupt terminal here","interrupt process now"}),
        keys("terminal","terminal.begin","ctrl+a",{"start of line","go to line start","beginning of line","start of command","move to line start"},
            {"start of command for me","beginning of line here"}),
        keys("terminal","terminal.end","ctrl+e",{"end of line","go to line end","end of this line","end of command","move to line end"},
            {"go to line end real quick","end of command now","just end of line","move to line end now"}),
        keys("terminal","terminal.erase","ctrl+u",{"clear line","delete line","clear command","erase line","clear command line"},
            {"delete line for me","clear command line real quick"}),
        keys("terminal","terminal.remote","cmd+shift+k",{"remote connection","new remote connection","open remote connection","connect to server","show remote connections"},
            {"connect to server now","just new remote connection","open remote connection now"}),
        keys("terminal","terminal.pasteEscaped","ctrl+cmd+v",{"paste escaped","paste escaped text","paste with escapes","paste escaped clipboard","escape and paste"},
            {"paste escaped text real quick","paste with escapes now","paste escaped here"}),
        menu("iterm","iterm.split","Shell/Split Vertically with Current Profile",{"split right","vertical split","split pane","split vertically","split terminal"}),
        menu("iterm","iterm.splitDown","Shell/Split Horizontally with Current Profile",{"split down","horizontal split","split below","split horizontally","new pane below"},
            {"horizontal split for me","new pane below right now"}),
        keys("warp","warp.split","cmd+d",{"split right","vertical split","split pane","split vertically","split terminal"},
            {"split vertically for me","split vertically here","split pane real quick"}),
        keys("warp","warp.splitDown","cmd+shift+d",{"split down","horizontal split","split below","split horizontally","new pane below"},
            {"split down here","just horizontal split","horizontal split right now"}),
        keys("warp","warp.restore","cmd+shift+t",restoreTab,
            {"just undo closing the tab","bring back tab for me","restore my last tab right now","restore last closed tab for me"}),
        // Development tools. App-specific menu actions check their enabled state.
        keys("code","code.palette","cmd+shift+p",{"command palette","show commands","open command palette","all commands","show command palette"}),
        keys("code","code.terminal","ctrl+grave",{"integrated terminal","toggle terminal","show terminal panel","toggle integrated terminal","open terminal panel"},
            {"just show terminal panel"}),
        keys("code","code.quick","cmd+p",{"quick open","go to file","find file","open file by name","search files"},
            {"quick open for me","open file by name here","quick open real quick"}),
        keys("code","code.line","ctrl+g",{"go to line","jump to line","find line","line number","go to line number"},
            {"just go to line"}),
        keys("code","code.problems","cmd+shift+m",{"problems","show problems","open problems","problems panel","show errors"},
            {"show errors now","just open problems"}),
        keys("code","code.symbol","cmd+shift+o",{"go to symbol","find symbol","search symbols","open symbol","jump to symbol"},
            {"jump to symbol now","find symbol now","open symbol right now"}),
        keys("code","code.comment","cmd+/",{"comment line","toggle comment","comment this","comment out","uncomment line"},
            {"uncomment line here"}),
        keys("code","code.new","cmd+n",{"new file","create file","new document","untitled file","empty file"},
            {"untitled file now"}),
        menu("phpstorm","phpstorm.action","Help/Find Action…",{"find action","search actions","open find action","look up action","find an action"}),
        menu("phpstorm","phpstorm.search","Navigate/Search Everywhere",{"search everywhere","global search","find anything","search project","open search everywhere"}),
        menu("phpstorm","phpstorm.file","Navigate/File…",{"go to file","find file","quick open","open file by name","search files"},
            {"just quick open","just go to file","search files real quick"}),
        menu("phpstorm","phpstorm.format","Code/Reformat Code",{"format code","reformat","format file","reformat code","format this file"},
            {"format file now","format code now"}),
        menu("phpstorm","phpstorm.terminal","View/Tool Windows/Terminal",{"integrated terminal","terminal panel","show terminal","toggle terminal","open terminal panel"},
            {"toggle terminal right now","terminal panel here","terminal panel for me"}),
        menu("xcode","xcode.quick","File/Open Quickly…",{"open quickly","quick open","find file","open file by name","go to file"},
            {"open quickly right now","open file by name real quick","open file by name right now"}),
        menu("xcode","xcode.build","Product/Build",{"build","build project","build target","compile project","build app"},
            {"just build project","just build app","compile project for me","build target real quick"}),
        // Productivity, communication and media
        keys("notes","notes.new","cmd+n",{"new note","create note","start note","add a note","make a note"},
            {"create note right now","new note here"}),
        keys("notes","notes.folder","cmd+shift+n",{"new folder","new notes folder","add folder","make folder","create notes folder"},
            {"create notes folder real quick"}),
        keys("notes","notes.checklist","cmd+shift+l",{"checklist","make checklist","start checklist","toggle checklist","add checklist"},
            {"toggle checklist now"}),
        keys("notes","notes.check","cmd+shift+u",{"check item","mark item","toggle check","uncheck item","mark as done"},
            {"uncheck item for me","toggle check here","mark item now","uncheck item right now"}),
        menu("mail","mail.compose","File/New Message",{"compose","new email","compose email","new message","write an email"},
            {"new message real quick","new email here","write an email real quick","compose email here"}),
        menu("mail","mail.reply","Message/Reply",{"reply","reply to email","reply to message","write reply","answer email"},
            {"reply to message now"}),
        menu("messages","messages.new","File/New Message",{"new message","compose","start a conversation","write a message","new conversation"}),
        menu("calendar","calendar.today","View/Go to Today",{"today","go to today","show today","jump to today","back to today"},
            {"go to today here","show today for me","today real quick"}),
        menu("calendar","calendar.new","File/New Event",{"new event","create event","add an event","create calendar event","add appointment"},
            {"create calendar event for me","just create event","add appointment right now"}),
        keys("slack","slack.search","cmd+k",{"quick switcher","search slack","jump to channel","switch channels","find conversation"},
            {"switch channels real quick","search slack for me","just search slack","jump to channel for me"}),
        keys("slack","slack.compose","cmd+n",{"new message","compose","message someone","start conversation","new direct message"},
            {"compose now","just new direct message"}),
        keys("slack","slack.status","cmd+shift+y",{"set status","update status","change my status","edit status","change status"},
            {"change status right now","just change status"}),
        menu("whatsapp","whatsapp.chat","File/New Chat",{"new chat","start chat","compose","new conversation","start a conversation"},
            {"new chat now","compose for me","start a conversation here"}),
        menu("discord","discord.search","Edit/Find",{"find message","search messages","find in channel","search this channel","find text"},
            {"search messages now","find message real quick","just find text","find message for me"}),
        keys("spotify","spotify.search","cmd+k",{"search spotify","search music","find song","open search","search tracks"},
            {"search tracks right now","open search here","search tracks real quick","search spotify for me","just search tracks"}),
        keys("spotify","spotify.shuffle","alt+s",{"shuffle","shuffle songs","shuffle music","toggle shuffle","shuffle tracks"},
            {"shuffle tracks now","shuffle music now","toggle shuffle real quick","shuffle real quick"}),
        keys("spotify","spotify.repeat","alt+r",{"repeat song","toggle repeat","cycle repeat","repeat track","repeat mode"},
            {"repeat mode now","just repeat mode"}),
        keys("spotify","spotify.library","alt+shift+0",{"library","show library","my library","open library","go to library"},
            {"library now","open library here","library here"}),
        menu("music","music.next","Controls/Next",{"next song","skip song","next track","skip track","skip this song"},
            {"just skip this song"}),
        menu("music","music.previous","Controls/Previous",{"previous song","last track","previous track","go back a song","last song"},
            {"just last track","previous track right now","previous track here","go back a song here","just previous track","previous song now"}),
        menu("quicktime","quicktime.record","File/New Screen Recording",{"screen recording","new screen recording","open screen recorder","show screen recording","record screen"},
            {"new screen recording real quick","screen recording for me","open screen recorder for me"}),
        keys("preview","preview.next","alt+down",{"next page","page forward","go to next page","one page forward","forward a page"}),
        keys("preview","preview.previous","alt+up",{"previous page","go back a page","page back","go to previous page","back one page"},
            {"just back one page","just previous page","back one page for me"}),
        keys("preview","preview.fit","cmd+alt+9",{"fit images","zoom all to fit","fit all","fit to window","fit all images"},
            {"just fit all"}),
        keys("preview","preview.actual","cmd+alt+0",{"actual size","actual image size","reset zoom","original size","normal size"},
            {"actual size here","actual size real quick","just actual image size"}),
        keys("preview","preview.background","cmd+shift+k",{"remove background","remove image background","delete background","cut out background","erase background"},
            {"just cut out background","just erase background","cut out background real quick","cut out background here"})
    };
    // The model sees actual application and site names. The caller must
    // still supply the corresponding entity before a binding can run.
    for (const auto& app:apps) {
        auto name=normalize(app.name);
        auto bare=(name=="screenshot" ? "open the screenshot app" : name);
        Phrases launch{bare,"open "+name,"launch "+name,"switch to "+name,"start "+name};
        for (const auto& alias:app.aliases)
            launch.insert(launch.end(),{alias,"open "+alias,"launch "+alias});
        Phrases openAliases,quitAliases;
        for (string prefix:{"open up ","bring up ","switch over to ","start up ","pull up ","go to ",
                            "show me ","launch the app ","take me to ","bring me to ","open the app ","switch back to "})
            openAliases.push_back(prefix+name);
        for (const auto& alias:app.aliases) {
            if (alias.ends_with(" app")) continue; // Parsed as an app qualifier.
            quitAliases.insert(quitAliases.end(),{"quit "+alias,"exit "+alias,"close "+alias});
        }
        catalog.push_back(simple(Kind::OpenApp,"applications","app.open",app.name,
            std::move(launch),std::move(openAliases)));
        catalog.push_back(simple(Kind::QuitApp,"applications","app.quitNamed",app.name,
            {"quit "+name,"close "+name,"exit "+name,"quit the "+name+" app","close my "+name},std::move(quitAliases)));
    }
    for (const auto& [name,host]:sites) {
        string site=namedApp(name)?name+" website":name;
        Phrases aliases;
        for (string prefix:{"open up ","bring up ","pull up ","take me to ","load ","browse to ","head to ",
                            "navigate to ","show me ","go over to ","bring me to ","visit the site ","open the site ",
                            "go to the site ","load up ","take me over to ","open the page for ","go straight to "})
            aliases.push_back(prefix+site);
        catalog.push_back(simple(Kind::OpenSite,"websites","website.open","https://"+host,
            {"open "+site,"visit "+site,"go to "+site,"show "+site,"open the "+site},std::move(aliases)));
    }
    auto addScroll=[&](string direction,Phrases aliases) {
        catalog.push_back(simple(Kind::Scroll,"scrolling","scroll."+direction,direction,
            {"scroll "+direction,"auto scroll "+direction,"move "+direction,"scroll further "+direction,"scroll a little "+direction,"scroll the page "+direction},std::move(aliases)));
    };
    addScroll("up",{"move up right now","move up real quick","just scroll up","scroll a little up now"});
    addScroll("down",{"scroll down now","scroll the page down real quick"});
    addScroll("left",{"scroll left real quick","scroll further left real quick"});
    addScroll("right",{"move right here"});
    // Same words and intent, different key bindings. Keep overrides beside
    // the catalog so the matcher and commands-list always agree.
    auto bind=[&](const string& group,const string& id,const string& chord,Phrases aliases) {
        auto base=std::find_if(catalog.begin(),catalog.end(),[&](const Definition& d){return d.action.id==id;});
        if (base==catalog.end()) throw std::logic_error("Unknown command override: "+id);
        catalog.push_back(keys(group,id,chord,base->phrases,std::move(aliases)));
    };
    bind("chromium-family","tab.next","cmd+alt+right",{"next tab here","switch to the next tab now","tab right here"});
    bind("chromium-family","tab.previous","cmd+alt+left",{"move to the previous tab real quick","previous tab here"});
    bind("chromium-family","clipboard.plain","cmd+shift+v",{"paste without formatting right now","paste unformatted real quick","paste as text real quick","paste unformatted for me"});
    bind("edge","browser.downloads","cmd+alt+l",{"downloads page now","download history here","downloads page for me","open downloads now","downloads now"});
    bind("edge","browser.devtools","f12",{"toggle devtools here","toggle devtools real quick","just open dev tools"});
    bind("edge","tab.next","cmd+pagedown",{"just switch to the next tab"});
    bind("edge","tab.previous","cmd+pageup",{"switch to previous tab for me","just previous tab"});
    bind("terminal","nav.top","cmd+home",{"go to the top now","just scroll all the way up","go to the top right now"});
    bind("terminal","nav.bottom","cmd+end",{"scroll all the way down now"});
    bind("terminal","nav.pageUp","cmd+pageup",{"previous page up now","one page up here","just scroll a page up"});
    bind("terminal","nav.pageDown","cmd+pagedown",{"next page down here","scroll a page down here","just page down","next page down real quick","next page down for me"});
    bind("finder","tab.close","cmd+w",{"close the tab right now"});
    bind("preview","tab.next","ctrl+tab",{"switch tabs real quick","just next tab","move to next tab real quick"});
    bind("preview","tab.previous","ctrl+shift+tab",{"tab left for me","go back a tab for me","previous tab now","tab left real quick"});
    return catalog;
}

const vector<Definition>& definitions() {
    static const auto catalog=buildCatalog();
    return catalog;
}

Json Action::describe() const {
    Json result{{"command",id},{"group",group}};
    if (!value.empty()) result[kind==Kind::Shortcut ? "shortcut" : kind==Kind::Menu ? "menu" : "value"]=value;
    if (!target.empty()) result["target"]=target;
    if (count!=1) result["count"]=count;
    if (kind==Kind::Scroll) {
        result["speed"]=speed;
        result["continuous"]=continuous;
    }
    if (seconds>0) result["duration_ms"]=std::llround(seconds*1000);
    return result;
}

Json commandCatalog() {
    Json entries=Json::array(), applications=Json::array();
    for (const auto& def:definitions()) {
        auto data=def.action.describe();
        data["phrases"]=def.phrases;
        for (const auto& alias:def.exactOnly) data["phrases"].push_back(alias);
        data["semantic"]=def.semantic;
        entries.push_back(std::move(data));
    }
    for (const auto& app:apps)
        applications.push_back({{"name",app.name},{"group",app.group},{"bundle",app.bundle},{"aliases",app.aliases}});
    return {{"commands",entries},{"applications",applications},{"websites",sites}};
}

} // namespace hearsay
