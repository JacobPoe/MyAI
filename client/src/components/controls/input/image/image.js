import React from "react";
import "./image.css"

const Image = (props) => {
    return (
        <>
            <div className="btn">
                <label htmlFor={"input__" + props.id}>Upload Image</label>
                <input
                    id={"input__" + props.id}
                    type="file"
                    accept="image/*"
                    ref={props.fileRef}
                    onChange={e => props.setFileName(e.target.value)} />
            </div>
            { props.fileName && (
                <h5>{props.fileName}</h5>
            )}
        </>
    );
}

export default Image;