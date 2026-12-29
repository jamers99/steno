import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui
import "Model.js" as Model

// Steno Live in the bar: a pen nib (red while recording; an amber crossed-out mic when
// muted) with the elapsed time, and a card with the live transcript and controls. Right-click
// to clean up the last transcript, or to quit: the service stops, and the widget is gone until
// Steno Live is opened again.
//
// It watches the state file the service rewrites whenever something changes, so an
// idle widget runs no timers or processes. Commands go through the `steno` CLI, always
// as an argument list, never through a shell.
BarWidget {
  id: root
  moduleName: "jamers99.steno"
  visible: phase !== "off"
  implicitWidth: visible ? barContent.implicitWidth : 0
  implicitHeight: visible ? barContent.implicitHeight : 0

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("i18n") }

  readonly property string home: Quickshell.env("HOME")
  readonly property string runtimeDir: Quickshell.env("XDG_RUNTIME_DIR")
  readonly property string cli: home + "/.local/bin/steno"
  readonly property string version: "@VERSION@" // filled in when installed
  readonly property string statePath: runtimeDir + "/steno/state.json"

  // The service's state as last written (null: not running).
  property var svc: null
  readonly property string phase: Model.phase(svc)
  readonly property bool live: phase === "recording" || phase === "muted"
  // The clean-up that's running, else that of the last meeting.
  readonly property var cleanup: (svc && svc.cleanup) || ({})
  readonly property bool cleaningUp: cleanup.status === "busy"
  readonly property string cleanupProgress: strings.t("cleanup.busy").arg(Commons.I18n.formatNumber(cleanup.percent || 0))
  property double nowMs: Date.now()

  property bool popupOpen: false
  property bool menuOpen: false
  function close() { popupOpen = false; menuOpen = false }
  onPhaseChanged: if (phase === "off") close()

  // What the card shows: the current (or last) meeting's lines and speakers.
  property var lines: []
  property string shownMeeting: ""
  property string shownTitle: ""
  property var speakerList: []
  property bool naming: false // a new list would wipe the name being typed
  property string flash: ""

  readonly property color recordColor: Commons.Color.urgent
  readonly property color mutedColor: Commons.Color.warning
  readonly property color textColor: Commons.Color.popups.text
  readonly property color dimText: Qt.darker(textColor, 1.5)
  // Speaker colours that read on light and dark themes alike.
  readonly property real speakerLightness: textColor.hslLightness > 0.5 ? 0.7 : 0.38
  function speakerColor(label) { return Qt.hsla(Model.hue(label), 0.6, speakerLightness, 1) }

  function run(args) {
    Quickshell.execDetached([cli].concat(args))
  }

  // ---------------------------------------------------------------- state

  FileView {
    id: stateFile
    path: root.statePath
    watchChanges: true
    printErrors: false
    onLoaded: root.applyState(text())
    onLoadFailed: root.svc = null
    onFileChanged: reload()
  }

  // The file can't be watched before the service creates it; look again now and then.
  Timer {
    interval: 5000
    repeat: true
    running: root.svc === null
    onTriggered: stateFile.reload()
  }

  function applyState(raw) {
    var v = Model.parse(raw)
    if (v === null) return // caught mid-write; the next change event reads it again
    var before = svc ? svc.lines : -1
    var meetingBefore = svc ? svc.meeting_id : null
    var cleanupBefore = cleanup.status
    svc = v
    if (popupOpen && (v.lines !== before || v.meeting_id !== meetingBefore || cleanup.status !== cleanupBefore)) refreshLines()
  }

  // Ticks only while a meeting is live, for the elapsed time.
  Timer {
    interval: 1000
    repeat: true
    running: root.live
    triggeredOnStart: true
    onTriggered: root.nowMs = Date.now()
  }

  // ---------------------------------------------------------------- data for the card

  Process {
    id: linesProc
    property bool again: false
    stdout: StdioCollector {
      onStreamFinished: {
        var d = Model.parseReply(text)
        if (d !== null) {
          root.lines = Model.lines(d, 200)
          root.shownMeeting = String(d.meeting || "")
          root.shownTitle = Model.clip(d.title || "", 80)
        }
        if (linesProc.again) { linesProc.again = false; root.refreshLines() }
      }
    }
  }

  Process {
    id: speakersProc
    stdout: StdioCollector {
      onStreamFinished: {
        var d = Model.parseReply(text)
        if (d !== null && !root.naming) root.speakerList = Model.speakers(d, 12)
      }
    }
  }

  function refreshLines() {
    if (svc === null) return
    if (linesProc.running) { linesProc.again = true; return }
    // All that's shown, not just what's new: who said earlier lines can change.
    linesProc.command = [cli, "lines", "last=200", "--json"]
    linesProc.running = true
    if (!speakersProc.running) {
      speakersProc.command = [cli, "speakers", "--json"]
      speakersProc.running = true
    }
  }

  onPopupOpenChanged: {
    if (popupOpen) {
      stateFile.reload()
      shownMeeting = ""
      refreshLines()
    }
  }

  // ---------------------------------------------------------------- the bar

  // A clear bar takes its text colour from the wallpaper, where the theme's red and amber
  // can wash out: keep the hue, but go dark or light along with that text.
  function barTint(c) {
    if (!bar || !bar.transparent) return c
    return Qt.hsla(c.hslHue, Math.max(c.hslSaturation, 0.65), bar.barForeground.hslLightness > 0.5 ? 0.72 : 0.27, 1)
  }

  readonly property string tooltip: phase === "muted" ? strings.t("tooltip.muted")
                                  : live ? strings.t("tooltip.recording").arg(Model.elapsed(svc.started_at, nowMs))
                                  : strings.t("tooltip.idle")
  function press(mouseButton) {
    if (mouseButton === Qt.MiddleButton && live) {
      run(["toggle-mute"])
      return
    }
    var menu = mouseButton === Qt.RightButton
    var opening = menu ? !menuOpen : !popupOpen
    close() // the bar has room for one of them at a time
    if (opening && menu) menuOpen = true
    else if (opening) popupOpen = true
  }

  Grid {
    id: barContent
    anchors.centerIn: parent
    // One column without the time too, or its (negative) spacing would eat into the icon's slot.
    columns: root.vertical || !root.live ? 1 : 2
    // The icon's slot has room around it; close it up to the time.
    columnSpacing: -Style.space(9)

    WidgetButton {
      bar: root.bar
      // md-fountain_pen_tip; md-microphone_off when muted
      text: root.phase === "muted" ? "\u{F036D}" : "\u{F0D13}"
      active: root.live
      activeColor: root.barTint(root.phase === "muted" ? root.mutedColor : root.recordColor)
      tooltipText: root.tooltip
      onPressed: function(mouseButton) { root.press(mouseButton) }
    }
    WidgetButton {
      bar: root.bar
      horizontalMargin: 7
      // In the bar's own colour, so it's as easy to read as the clock.
      text: {
        var time = root.live ? Model.elapsed(root.svc.started_at, root.nowMs) : ""
        return root.vertical ? time.replace(/:/g, "\n") : time
      }
      tooltipText: root.tooltip
      onPressed: function(mouseButton) { root.press(mouseButton) }
    }
  }

  // ---------------------------------------------------------------- the right-click menu

  PopupCard {
    id: menu
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.menuOpen
    padding: Style.spacing.sm
    contentWidth: menu.fittedContentWidth(Math.max(cleanUpRow.visible ? cleanUpRow.contentWidth : 0, quitRow.contentWidth)
                                          + menu.verticalContentInset)
    contentHeight: menu.fittedContentHeight(menuRows.implicitHeight)

    Column {
      id: menuRows
      width: parent.width

      PopupMenuRow {
        id: cleanUpRow
        visible: root.cleaningUp || root.cleanup.status === "available"
        enabled: !root.cleaningUp
        opacity: root.cleaningUp ? 0.6 : 1
        text: root.cleaningUp ? root.cleanupProgress : strings.t("action.cleanUp")
        onTriggered: {
          root.close()
          root.run(["clean-up", "meeting=" + root.cleanup.meeting])
        }
      }
      PopupMenuRow {
        id: quitRow
        text: root.live ? strings.t("action.stopAndQuit") : strings.t("action.quit")
        onTriggered: {
          root.close()
          // The service finishes the last words of a meeting before it exits.
          Quickshell.execDetached(["systemctl", "--user", "stop", "steno"])
        }
      }
    }
  }

  // ---------------------------------------------------------------- the card

  component Label: Text {
    textFormat: Text.PlainText
    color: root.textColor
    font.family: Style.font.family
    font.pixelSize: Style.font.body
    wrapMode: Text.Wrap
  }

  // Not a PopupCard: that only gets keys once the pointer has left it and come back, so
  // the title and names couldn't be typed in.
  KeyboardPanel {
    id: popup
    focusTarget: column
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    contentWidth: popup.fittedContentWidth(Style.space(440))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      width: parent.width
      Keys.onEscapePressed: root.close()
      spacing: Style.space(8)

      // Header: title and what's happening.
      Row {
        width: parent.width
        spacing: Style.space(8)

        Rectangle {
          width: Style.space(10); height: width; radius: width / 2
          anchors.verticalCenter: parent.verticalCenter
          color: root.phase === "muted" ? root.mutedColor : root.live ? root.recordColor : root.dimText
        }

        Label {
          visible: root.shownMeeting === ""
          width: parent.width - Style.space(18)
          font.pixelSize: Style.font.subtitle
          font.bold: true
          wrapMode: Text.NoWrap
          text: "Steno Live"
        }

        // The meeting's title: click to rename it, Enter to save.
        TextField {
          id: titleField
          visible: root.shownMeeting !== ""
          width: parent.width - Style.space(18)
          anchors.verticalCenter: parent.verticalCenter
          foreground: root.textColor
          font.pixelSize: Style.font.subtitle
          font.bold: true
          placeholderText: strings.t("title.untitled")
          background.opacity: activeFocus || hovered ? 1 : 0
          maximumLength: 120
          readonly property string current: root.live ? (root.svc.title || "") : root.shownTitle
          onCurrentChanged: if (!activeFocus) text = current
          Component.onCompleted: text = current
          onAccepted: {
            var title = Model.cleanName(text, 120)
            if (title !== "" && title !== current) {
              root.run(["rename", "title=" + title, "meeting=" + root.shownMeeting])
              root.shownTitle = title
            }
            column.forceActiveFocus()
          }
          Keys.onEscapePressed: column.forceActiveFocus() // back to the title as it was
          onActiveFocusChanged: if (!activeFocus) text = current
        }
      }

      Label {
        width: parent.width
        color: root.dimText
        text: {
          if (!root.live && root.shownMeeting === "") return strings.t("status.idle")
          if (!root.live) {
            var cleaned = root.cleanup.status === "done" && root.cleanup.meeting === root.shownMeeting
            return strings.t("lastMeeting") + (cleaned ? " · " + strings.t("cleanup.done") : "")
          }
          var parts = [root.phase === "muted" ? strings.t("status.muted")
                       : strings.t("status.recording") + " " + Model.elapsed(root.svc.started_at, root.nowMs)]
          if (root.svc.in_call) parts.push(root.svc.call_app ? strings.t("mode.callWith").arg(Model.clip(root.svc.call_app, 30)) : strings.t("mode.call"))
          else parts.push(strings.t("mode.room"))
          parts.push(strings.tn("lines", root.svc.lines).arg(Commons.I18n.formatNumber(root.svc.lines)))
          return parts.join(" · ")
        }
      }

      // The mic being recorded (on a call, the one the call uses).
      Label {
        width: parent.width
        visible: root.phase === "recording" && !!root.svc.mic
        color: root.dimText
        font.pixelSize: Style.font.caption
        text: visible ? "\u{F036C} " + Model.clip(root.svc.mic, 60) : "" // md-microphone
      }

      // Model, recovery and clean-up progress, and errors.
      Label {
        width: parent.width
        visible: text !== ""
        color: (root.svc && (root.svc.error || root.svc.model_status === "failed")) ? root.recordColor : root.dimText
        font.pixelSize: Style.font.caption
        text: {
          var s = root.svc
          if (!s) return ""
          if (s.error) return Model.clip(s.error, 300)
          if (s.model_status === "failed") return strings.t("model.failed").arg(Model.clip(s.model_error || "", 200))
          if (s.model_status === "downloading") return strings.t("model.downloading").arg(Commons.I18n.formatNumber(Math.round((s.model_progress || 0) * 100)))
          if (s.model_status === "loading" && root.live) return strings.t("model.loading")
          if (s.recovering && s.recovering.length > 0) return strings.t("recovering")
          if (root.cleaningUp) return root.cleanupProgress
          if (root.cleanup.error) return strings.t("cleanup.failed").arg(Model.clip(root.cleanup.error, 200))
          return ""
        }
      }

      // The transcript.
      Rectangle {
        width: parent.width
        height: Style.space(260)
        color: "transparent"
        border.color: Qt.rgba(root.textColor.r, root.textColor.g, root.textColor.b, 0.12)
        border.width: 1
        radius: Style.space(4)

        Label {
          anchors.centerIn: parent
          width: parent.width - Style.space(24)
          horizontalAlignment: Text.AlignHCenter
          visible: root.lines.length === 0
          color: root.dimText
          text: strings.t("empty")
        }

        ListView {
          id: transcript
          anchors.fill: parent
          anchors.margins: Style.space(8)
          clip: true
          spacing: Style.space(4)
          model: root.lines
          boundsBehavior: Flickable.StopAtBounds
          // Follow new lines unless the user scrolled up to read.
          property bool following: true
          onMovementEnded: following = atYEnd
          onCountChanged: if (following) Qt.callLater(positionViewAtEnd)

          delegate: Column {
            required property var modelData
            width: ListView.view.width
            spacing: 0

            Row {
              spacing: Style.space(6)
              Label {
                wrapMode: Text.NoWrap
                font.pixelSize: Style.font.caption
                color: root.dimText
                text: modelData.clock
              }
              Label {
                wrapMode: Text.NoWrap
                font.pixelSize: Style.font.caption
                font.bold: true
                color: modelData.mark ? root.mutedColor
                     : root.speakerColor(modelData.speaker)
                text: modelData.mark ? "★ " + modelData.text : modelData.who
              }
            }
            Label {
              width: parent.width
              visible: !modelData.mark
              text: modelData.text
            }
          }
        }
      }

      // Controls.
      Row {
        spacing: Style.space(6)

        Button {
          text: root.live ? strings.t("action.stop") : strings.t("action.start")
          bordered: true
          onClicked: root.run([root.live ? "stop" : "start"])
        }
        Button {
          visible: root.live
          text: root.phase === "muted" ? strings.t("action.resume") : strings.t("action.mute")
          bordered: true
          onClicked: root.run([root.phase === "muted" ? "resume" : "mute"])
        }
        Button {
          visible: !root.live && root.svc !== null && !!root.svc.resumable
          text: strings.t("action.continue")
          bordered: true
          onClicked: root.run(["start", "--resume"])
        }
        Button {
          visible: root.shownMeeting !== ""
          iconText: "\u{F0770}" // md-folder_open
          tooltipText: strings.t("action.openFolder")
          onClicked: {
            Quickshell.execDetached(["xdg-open", root.home + "/.local/share/steno/meetings/" + root.shownMeeting])
            root.close()
          }
        }
      }

      // Quick markers: a timestamped ★ line in the transcript.
      Column {
        width: parent.width
        spacing: Style.space(4)
        visible: root.phase === "recording"

        Row {
          spacing: Style.space(6)
          Repeater {
            model: ["action", "decision", "important"]
            delegate: Button {
              required property string modelData
              text: "★ " + strings.t("mark." + modelData)
              bordered: true
              onClicked: {
                root.run(["mark", modelData])
                root.flash = strings.t("marked").arg(strings.t("mark." + modelData))
                flashTimer.restart()
              }
            }
          }
        }
        Label {
          visible: root.flash !== ""
          font.pixelSize: Style.font.caption
          color: root.dimText
          text: root.flash
        }
        Timer { id: flashTimer; interval: 2500; onTriggered: root.flash = "" }
      }

      // Speakers: give a label a name (for this meeting; Claude can also save a voice).
      Column {
        width: parent.width
        spacing: Style.space(4)
        visible: root.speakerList.length > 0

        Label {
          font.pixelSize: Style.font.caption
          font.bold: true
          color: root.dimText
          text: strings.t("speakers")
        }

        Repeater {
          model: root.speakerList
          delegate: Row {
            required property var modelData
            spacing: Style.space(8)
            width: column.width

            Label {
              width: Style.space(56)
              anchors.verticalCenter: parent.verticalCenter
              wrapMode: Text.NoWrap
              elide: Text.ElideRight
              font.bold: true
              color: root.speakerColor(modelData.key)
              text: modelData.key
            }
            TextField {
              width: Style.space(130)
              anchors.verticalCenter: parent.verticalCenter
              placeholderText: strings.t("speaker.namePlaceholder")
              text: modelData.name
              font.family: Style.font.family
              onActiveFocusChanged: root.naming = activeFocus
              onAccepted: {
                var name = Model.cleanName(text)
                if (name !== "") root.run(["name", "speaker=" + modelData.key, "name=" + name, "meeting=" + root.shownMeeting])
                column.forceActiveFocus()
              }
            }
            Label {
              width: parent.width - Style.space(202)
              anchors.verticalCenter: parent.verticalCenter
              wrapMode: Text.NoWrap
              elide: Text.ElideRight
              font.pixelSize: Style.font.caption
              color: root.dimText
              text: modelData.sample
            }
          }
        }
      }

      Label {
        // The panel's own version too if it's older: the shell keeps running it until it restarts.
        readonly property string service: root.svc ? root.svc.version || "" : ""
        font.pixelSize: Style.font.caption
        color: root.dimText
        text: (root.live ? strings.t("saved") + " · " : "")
              + (service !== "" && service !== root.version ? strings.t("version.stalePanel").arg(service).arg(root.version)
                 : "v" + root.version)
      }
    }
  }
}
