import React, {useRef, useState} from "react";

import { IOService } from "jake-compoenents/dist/services/io.service";

import AudioRecorder from "jake-compoenents/dist/components/controls/audio-recorder/audio-recorder";
import Checkbox from "jake-compoenents/dist/components/controls/input/checkbox/checkbox";
import Image from "jake-compoenents/dist/components/controls/input/image/image";
import Text from "jake-compoenents/dist/components/controls/input/text/text";
import Button from "jake-compoenents/dist/components/controls/button/button";

import "./chatbot.css";
import ChatWindow from "../views/chat-window/chat-window";
import { HTTPService } from "../../services/http.service";

const ttsWarningMsg = "Request TTS replies (this will significantly increase response times and resource consumption).";
const recorderLabelTalk = "Record audio using your system microphone and get a chatbot response.";

const Chatbot = (props) => {
    const fileRef = useRef(null);
    const [fileName, setFileName] = React.useState("");
    const [message, setMessage] = React.useState("");
    const [messages, setMessages] = React.useState([]);
    const [requestNarratedResponses, setRequestNarratedResponses] = useState(false);

    const submitTextPrompt = async () => {
        const newMessages = [];
        if (message.length) {
            newMessages.push({ text: message, type: 'user' });
        }
        if (fileName.length) {
            newMessages.push({ text: fileName, type: 'user' });
        }

        setMessages(previousMessages => [...previousMessages, ...newMessages]);
        setMessage("");
        setFileName("");

        const file = fileRef;
        await IOService.postTextPrompt({
            message,
            file,
            requestNarratedResponses
        })
            .then((response) => {
                setMessages(prevMessages => [...prevMessages, {text: response.text, type: 'system'}]);
                fileRef.current.value = "";
            })
    }

    return (
        <div id={ props.id ? props.id : '' + "--chatbot-view" }>
            <ChatWindow id={props.id} messages={messages} />
            <div className={"prompt-controls"}>
                <div className={"row post-prompt__text"}>
                    <Text id={"prompt-chatbot"} text={message} onChangeHandler={setMessage} />
                    <Image id={"upload-image"} fileRef={fileRef} fileName={fileName} setFileName={setFileName} />
                    <div className={"row-right post-prompt__tts"}>
                        <Button id={"post-prompt__text"} onClickHandler={submitTextPrompt} text={"Send ⮚"} />
                        <AudioRecorder
                            id={"post-prompt__audio__question"}
                            requestNarratedResponses={requestNarratedResponses}
                            setMessagesRef={setMessages}
                            mode="question"
                            text="TALK"
                            buttonLabel={recorderLabelTalk}
                        />
                        <Checkbox
                            id={"request-narrated-responses"}
                            action={"TTS"}
                            alignment={"right"}
                            checked={requestNarratedResponses}
                            onChangeHandler={setRequestNarratedResponses}
                            label={ttsWarningMsg}
                            type={"checkbox"}
                        />
                    </div>
                </div>
            </div>
        </div>
    )
}

export default Chatbot;