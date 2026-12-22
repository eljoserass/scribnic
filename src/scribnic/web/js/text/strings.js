/**
 * Every text of the interface. To add a language, translate `es`, add it to
 * `translations`, and choose it in `language`.
 */

const es = {
  pageTitle: "Scribnic",
  recordingTitle: (time) => `Grabando ${time}`,

  header: {
    change: "Conexión",
    states: {
      connecting: "Conectando con el box",
      unreachable: "Sin conexión con el box",
      unauthorized: "Código de acceso incorrecto",
      not_a_box: "La dirección no es de un box",
      loading: "El box está cargando los modelos",
      ready: "Box listo",
      busy: "Box ocupado",
      error: "El box tiene un problema",
    },
  },

  connect: {
    title: "Conectar con el box",
    intro:
      "El box de la mesa tiene el micrófono y los modelos. Esta página lo maneja y " +
      "guarda las notas en este navegador.",
    address: "Dirección del box",
    addressHelp: "Aparece en la pantalla del box al arrancar. Ejemplo: 192.168.1.20:8000",
    code: "Código de acceso",
    codeHelp: "El box lo muestra junto a la dirección.",
    showCode: "Mostrar código",
    remembered:
      "La dirección y el código se recuerdan en este navegador. En un ordenador " +
      "compartido, olvídalos al terminar.",
    submit: "Conectar",
    connecting: "Conectando…",
    back: "Volver a las consultas",
    forget: "Olvidar dirección y código",
    invalidAddress: "Eso no parece una dirección. Ejemplo: 192.168.1.20:8000",
  },

  errors: {
    unreachable:
      "El box no responde. Comprueba que está encendido, que la dirección es correcta " +
      "y que este ordenador está en la misma red.",
    crossOrigin: (origin) =>
      `Si el box está encendido, puede que no acepte páginas abiertas desde ${origin}.`,
    unauthorized: "El código de acceso no es correcto.",
    not_a_box:
      "En esa dirección responde algo, pero no es un box de Scribnic. Revisa la " +
      "dirección y el puerto.",
    not_ready: "El box todavía no está listo. Espera a que cargue los modelos.",
    busy: "El box está ocupado con otra consulta.",
    wrong_state: "La consulta ya había cambiado de estado en el box.",
    not_found: "El box ya no tiene esta consulta.",
    too_large: "El archivo es demasiado grande para el box.",
    invalid_input: "El box no puede leer ese archivo. Tiene que ser un WAV.",
    other: "El box no ha podido hacerlo.",
    detail: (text) => `Detalle del box: ${text}`,
    storage:
      "No se puede guardar en este navegador. Copia el texto antes de cerrar la página.",
    noStorage:
      "Este navegador no deja guardar datos, así que las notas se perderían. Sal del " +
      "modo privado o usa otro navegador.",
  },

  list: {
    start: "Nueva consulta",
    title: "Consultas de hoy",
    record: "Grabar",
    recordHelp: "Graba el micrófono del box, no el de este ordenador.",
    upload: "Subir WAV",
    starting: "Abriendo el micrófono…",
    uploading: "Enviando el archivo al box…",
    empty: "Hoy no hay consultas. Pulsa Grabar para empezar la primera.",
    earlier: (count) => `Días anteriores (${count})`,
    noText: "Sin texto",
    waiting: {
      connecting: "Conectando con el box. Las notas guardadas ya se pueden abrir.",
      loading:
        "El box está cargando los modelos. Puede tardar unos minutos; Grabar se " +
        "activará solo.",
      offline: "Las notas guardadas en este navegador se pueden abrir y firmar igual.",
      retrying: "Se vuelve a intentar cada pocos segundos.",
      otherConsultation:
        "El box está grabando o procesando una consulta que no se empezó en este " +
        "navegador.",
      openOther: "Abrir esa consulta",
      busy: "El box está ocupado. Grabar se activará cuando termine.",
    },
    states: {
      recording: "Grabando",
      transcribing: "Transcribiendo",
      writing_note: "Redactando la nota",
      done: "Por firmar",
      signed: "Firmada",
      error: "Sin nota",
      cancelled: "Cancelada",
      lost: "Interrumpida",
    },
  },

  consultation: {
    title: (time) => `Consulta de las ${time}`,
    back: "Todas las consultas",
    missing: "Esta consulta no está en este navegador.",
    transcript: "Transcripción",
    noTranscript: "No hay transcripción.",
  },

  recording: {
    label: "Grabando",
    elapsed: "Tiempo grabado",
    level: "Micrófono",
    finish: "Terminar",
    finishing: "Terminando…",
    cancel: "Cancelar",
    waitingForText: "El texto aparecerá aquí a medida que se transcriba.",
    noTextYet:
      "Aún no hay texto. Si ya estáis hablando, comprueba el micrófono del box.",
    lost:
      "Se ha perdido la conexión con el box. El box sigue grabando. Reconectando…",
    lostHelp: "Si se ha apagado, la grabación se ha cortado: comprueba que está encendido.",
    elsewhere: (address) =>
      `Esta consulta empezó en el box ${address} y la página no está conectada a él.`,
    returnToIt: "Volver a la consulta",
  },

  processing: {
    transcribing: "Terminando la transcripción",
    writing_note: "Redactando la nota",
    help: "Puedes salir de esta pantalla. La nota aparecerá en la lista.",
    lost: "Se ha perdido la conexión. El box sigue trabajando. Reconectando…",
    cancel: "Cancelar",
  },

  cancelDialog: {
    title: "¿Descartar esta consulta?",
    text: "El box dejará de trabajar en ella y no habrá nota.",
    confirm: "Descartar",
    keep: "Seguir",
  },

  cancelled: "Consulta cancelada. No se ha escrito ninguna nota.",

  note: {
    title: "Nota",
    review:
      "Esta nota la ha escrito un modelo y puede tener errores u omisiones. Un " +
      "profesional debe revisarla antes de firmar.",
    placeholder: "Escribe la nota aquí.",
    saved: (time) => `Guardado en este navegador, ${time}`,
    savedInitially: "Guardado en este navegador",
    sign: "Firmar nota",
    signed: (when) => `Firmada el ${when}`,
    locked: "La nota está bloqueada.",
    reopen: "Reabrir para editar",
    reopened: (when) => `Se reabrió una versión firmada el ${when}. Hay que volver a firmar.`,
    notSent:
      "Scribnic todavía no envía notas a la historia clínica. Cópiala o descárgala.",
  },

  problems: {
    note_failed: "La nota ha fallado, pero la transcripción está completa. Puedes escribir la nota a mano.",
    failed: "La consulta ha fallado en el box y no hay transcripción.",
    empty_transcript:
      "El box no ha reconocido ninguna voz. Comprueba el micrófono antes de la próxima consulta.",
    empty_note: "El modelo no ha escrito ninguna nota. Puedes escribirla a mano.",
    lost:
      "El box ha perdido esta consulta antes de terminarla, quizá porque se reinició. " +
      "Aquí está el texto que llegó.",
  },

  data: {
    title: "Dónde están los datos",
    box: "En el box",
    boxHas:
      "Audio, transcripción y nota original. Se borrarán en cuanto esta página " +
      "conecte con el box.",
    boxActive: "Audio y transcripción, hasta que la consulta termine.",
    boxEmpty: "Nada. El box ya no tiene esta consulta.",
    boxOther: (address) =>
      `Audio, transcripción y nota original, en ${address}. Se borrarán cuando esta ` +
      "página vuelva a conectar con ese box.",
    browser: "En este navegador",
    browserHas: "Transcripción, nota y firma, sin cifrar.",
    deleteFromBrowser: "Borrar de aquí",
    dialogTitle: "¿Borrar esta consulta de este navegador?",
    dialogText: "Se borran la transcripción, la nota y la firma. No se puede deshacer.",
    dialogBoxCopy:
      "El box todavía tiene su copia. Esta página ya no podrá borrarla: el box lo hará " +
      "por su cuenta pasado un tiempo.",
    deleteHere: "Borrar la consulta",
    keep: "No borrar",
  },

  actions: {
    copy: "Copiar nota",
    copied: "Nota copiada.",
    copyFailed: "El navegador no deja copiar. Selecciona el texto y pulsa Ctrl+C.",
    download: "Descargar",
    downloaded: "Nota descargada en este ordenador.",
    fileName: (time) => `nota-${time}.txt`,
  },
};

const translations = { es };

export const language = "es";
export const strings = translations[language];
