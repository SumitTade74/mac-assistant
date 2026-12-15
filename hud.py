"""Siri-style overlay: a floating glass panel with an animated orb, plus a menu bar icon.

All public HUD methods are thread-safe; they hop onto the main (AppKit) thread.
"""

from __future__ import annotations

import math
import os

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSBackingStoreBuffered,
    NSBezierPath,
    NSColor,
    NSCompositingOperationSourceOver,
    NSFont,
    NSGraphicsContext,
    NSLineBreakByWordWrapping,
    NSMakeRect,
    NSMenu,
    NSMenuItem,
    NSPanel,
    NSScreen,
    NSStatusBar,
    NSStatusWindowLevel,
    NSTextField,
    NSVariableStatusItemLength,
    NSView,
    NSVisualEffectBlendingModeBehindWindow,
    NSVisualEffectMaterialHUDWindow,
    NSVisualEffectStateActive,
    NSVisualEffectView,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowCollectionBehaviorStationary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
)
from Foundation import NSObject, NSTimer
from PyObjCTools import AppHelper

# Siri-like blob colors per state (r, g, b).
PALETTES = {
    "listening": [(1.00, 0.10, 0.20), (0.85, 0.05, 0.45), (1.00, 0.35, 0.30)],
    "thinking": [(1.00, 0.25, 0.10), (0.90, 0.05, 0.25), (1.00, 0.50, 0.20)],
    "speaking": [(1.00, 0.15, 0.25), (1.00, 0.45, 0.40), (0.80, 0.05, 0.35)],
    "idle": [(0.60, 0.25, 0.28), (0.50, 0.20, 0.25), (0.65, 0.30, 0.30)],
}
WIDTH, MIN_H, MAX_H, ORB = 400, 96, 300, 64
PAD = 16


class OrbView(NSView):
    def initWithFrame_(self, frame):
        self = objc.super(OrbView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.phase = 0.0
        self.level = 0.0
        self.state = "idle"
        return self

    def isOpaque(self):
        return False

    def tick_(self, timer):
        if self.window() is None or not self.window().isVisible():
            return  # hidden: no animation, no CPU
        speed = {"thinking": 0.16, "speaking": 0.11}.get(self.state, 0.07)
        self.phase += speed
        self.level *= 0.85  # decay toward calm between mic updates
        self.setNeedsDisplay_(True)

    def drawRect_(self, rect):
        b = self.bounds()
        cx, cy = b.size.width / 2, b.size.height / 2
        base = min(cx, cy) * 0.52
        ctx = NSGraphicsContext.currentContext()
        ctx.saveGraphicsState()
        ctx.setCompositingOperation_(NSCompositingOperationSourceOver)
        energy = {
            "listening": 0.06 + 0.30 * self.level,
            "thinking": 0.10,
            "speaking": 0.08 + 0.08 * abs(math.sin(self.phase * 3)),
        }.get(self.state, 0.03)
        for i, (r, g, bl) in enumerate(PALETTES.get(self.state, PALETTES["idle"])):
            ang = self.phase * (1 + 0.35 * i) + i * 2.09
            rad = base * (1 + energy * math.sin(self.phase * 2.3 + i * 1.7))
            ox, oy = math.cos(ang) * base * 0.38, math.sin(ang) * base * 0.38
            NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, bl, 0.6).setFill()
            NSBezierPath.bezierPathWithOvalInRect_(
                NSMakeRect(cx + ox - rad, cy + oy - rad, 2 * rad, 2 * rad)
            ).fill()
        core = base * 0.30
        NSColor.colorWithCalibratedRed_green_blue_alpha_(1.0, 0.75, 0.75, 0.35).setFill()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - core, cy - core, 2 * core, 2 * core)).fill()
        ctx.restoreGraphicsState()


class MenuTarget(NSObject):
    def initWithHUD_(self, hud):
        self = objc.super(MenuTarget, self).init()
        if self is None:
            return None
        self.hud = hud
        return self

    def togglePause_(self, sender):
        self.hud.paused = not self.hud.paused
        sender.setTitle_("Resume listening" if self.hud.paused else "Pause listening")
        self.hud.set_icon()

    def toggleLogin_(self, sender):
        is_on, set_on = self.hud.login_item
        set_on(not is_on())
        sender.setState_(1 if is_on() else 0)

    def quit_(self, sender):
        os._exit(0)


class HUD:
    def __init__(self, login_item=None):
        """login_item: optional (is_enabled, set_enabled) callables for the "Start at login" switch."""
        self.login_item = login_item
        self.paused = False
        self._hide_token = 0
        app = NSApplication.sharedApplication()
        app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)  # no Dock icon

        self.panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, WIDTH, MIN_H),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered,
            False,
        )
        p = self.panel
        p.setLevel_(NSStatusWindowLevel)
        p.setOpaque_(False)
        p.setBackgroundColor_(NSColor.clearColor())
        p.setHasShadow_(True)
        p.setIgnoresMouseEvents_(True)
        p.setHidesOnDeactivate_(False)
        p.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )

        glass = NSVisualEffectView.alloc().initWithFrame_(NSMakeRect(0, 0, WIDTH, MIN_H))
        glass.setMaterial_(NSVisualEffectMaterialHUDWindow)
        glass.setBlendingMode_(NSVisualEffectBlendingModeBehindWindow)
        glass.setState_(NSVisualEffectStateActive)
        glass.setWantsLayer_(True)
        glass.layer().setCornerRadius_(24)
        glass.layer().setMasksToBounds_(True)
        p.setContentView_(glass)
        self.glass = glass

        self.orb = OrbView.alloc().initWithFrame_(NSMakeRect(PAD, 0, ORB, ORB))
        glass.addSubview_(self.orb)

        text_x = PAD + ORB + 12
        self.text_w = WIDTH - text_x - PAD
        self.title = NSTextField.labelWithString_("")
        self.title.setFont_(NSFont.systemFontOfSize_weight_(12, 0.3))
        self.title.setTextColor_(NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.6))
        self.title.setFrame_(NSMakeRect(text_x, 0, self.text_w, 16))
        glass.addSubview_(self.title)

        self.body = NSTextField.wrappingLabelWithString_("")
        self.body.setFont_(NSFont.systemFontOfSize_weight_(15, 0.2))
        self.body.setTextColor_(NSColor.whiteColor())
        self.body.cell().setLineBreakMode_(NSLineBreakByWordWrapping)
        self.body.setFrame_(NSMakeRect(text_x, 0, self.text_w, 20))
        glass.addSubview_(self.body)
        self._layout(MIN_H)

        self.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            1 / 30, self.orb, "tick:", None, True
        )

        # Menu bar icon
        self.menu_target = MenuTarget.alloc().initWithHUD_(self)
        self.status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        self.set_icon()
        menu = NSMenu.alloc().init()
        hint = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_('Say "Hey Mac" to talk', None, "")
        hint.setEnabled_(False)
        menu.addItem_(hint)
        menu.addItem_(NSMenuItem.separatorItem())
        pause = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Pause listening", "togglePause:", "")
        pause.setTarget_(self.menu_target)
        menu.addItem_(pause)
        if self.login_item:
            login = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Start at login", "toggleLogin:", "")
            login.setTarget_(self.menu_target)
            login.setState_(1 if self.login_item[0]() else 0)
            menu.addItem_(login)
        menu.addItem_(NSMenuItem.separatorItem())
        quit_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Quit Mac Assistant", "quit:", "q")
        quit_item.setTarget_(self.menu_target)
        menu.addItem_(quit_item)
        self.status_item.setMenu_(menu)

    def set_icon(self) -> None:
        """Red ◉ in the menu bar while listening, grey ◌ when paused."""
        from AppKit import NSAttributedString, NSForegroundColorAttributeName

        title, color = ("◌", NSColor.secondaryLabelColor()) if self.paused else ("◉", NSColor.systemRedColor())
        self.status_item.button().setAttributedTitle_(
            NSAttributedString.alloc().initWithString_attributes_(title, {NSForegroundColorAttributeName: color})
        )

    # ----- layout (main thread) -----

    def _layout(self, height: float) -> None:
        screen = NSScreen.mainScreen().visibleFrame()
        x = screen.origin.x + screen.size.width - WIDTH - 14
        y = screen.origin.y + screen.size.height - height - 10
        self.panel.setFrame_display_(NSMakeRect(x, y, WIDTH, height), True)
        self.glass.setFrame_(NSMakeRect(0, 0, WIDTH, height))
        self.orb.setFrameOrigin_((PAD, height - PAD - ORB if height > MIN_H else (height - ORB) / 2))
        self.title.setFrameOrigin_((PAD + ORB + 12, height - PAD - 14))
        body_h = height - PAD - 20 - 12
        self.body.setFrame_(NSMakeRect(PAD + ORB + 12, 12, self.text_w, body_h))

    def _set(self, state: str, title: str, text: str) -> None:
        self._hide_token += 1
        self.orb.state = state
        self.title.setStringValue_(title)
        self.body.setStringValue_(text)
        needed = self.body.cell().cellSizeForBounds_(NSMakeRect(0, 0, self.text_w, 10_000)).height
        self._layout(max(MIN_H, min(MAX_H, needed + PAD + 20 + 14)))
        self.panel.setAlphaValue_(1.0)
        self.panel.orderFrontRegardless()

    def _hide(self, token: int) -> None:
        if token == self._hide_token:  # nothing new was shown since the hide was scheduled
            self.orb.state = "idle"
            self.panel.orderOut_(None)

    # ----- thread-safe API -----

    def listening(self, text: str = "Listening…") -> None:
        AppHelper.callAfter(self._set, "listening", "Hey Mac", text)

    def heard(self, text: str) -> None:
        AppHelper.callAfter(self._set, "thinking", "You said", text)

    def thinking(self, text: str) -> None:
        AppHelper.callAfter(self._set, "thinking", "Working on it", text)

    def speaking(self, text: str) -> None:
        AppHelper.callAfter(self._set, "speaking", "Mac", text)

    def level(self, value: float) -> None:
        # Called ~33x a second from the audio thread; a plain attribute write is enough.
        self.orb.level = max(self.orb.level, value)

    def hide(self, after: float = 0.0) -> None:
        def schedule():
            token = self._hide_token
            AppHelper.callLater(after, self._hide, token)
        AppHelper.callAfter(schedule)

    def run(self) -> None:
        AppHelper.runEventLoop(installInterrupt=True)


class NullHUD:
    """Stand-in when running without the overlay (--no-hud)."""

    paused = False

    def listening(self, text: str = "") -> None: ...
    def heard(self, text: str) -> None: ...
    def thinking(self, text: str) -> None: ...
    def speaking(self, text: str) -> None: ...
    def level(self, value: float) -> None: ...
    def hide(self, after: float = 0.0) -> None: ...
